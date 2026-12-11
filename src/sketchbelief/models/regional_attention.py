"""Restrict selected prompt tokens to stroke-cluster masks during cross-attention.

The global caption remains visible everywhere. Each regional phrase can be read only
by queries inside its mask. Classifier-free guidance's unconditional half is left open.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor2_0


class RegionalCrossAttentionProcessor:
    """Shared processor for UNet and ControlNet self- and cross-attention layers."""

    def __init__(self) -> None:
        self.base = AttnProcessor2_0()
        # (token indices into the 77-length conditioning sequence, mask [1, 1, 64, 64])
        self.assignments: List[Tuple[Sequence[int], torch.Tensor]] = []
        self.enabled = False

    def set_assignments(self, assignments: List[Tuple[Sequence[int], torch.Tensor]]) -> None:
        self.assignments = assignments
        self.enabled = len(assignments) > 0

    def clear(self) -> None:
        self.assignments = []
        self.enabled = False

    def _spatial_bias(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        if hidden_states.ndim == 4:
            batch, _, height, width = hidden_states.shape
            query_len = int(height * width)
        else:
            batch, query_len, _ = hidden_states.shape
            side = int(round(query_len ** 0.5))
            if side * side != query_len:
                return None
            height = width = side
        key_len = int(encoder_hidden_states.shape[1])
        bias = torch.zeros((batch, query_len, key_len), device=hidden_states.device, dtype=torch.float32)
        cond_index = 1 if batch >= 2 else 0
        blocked = torch.finfo(torch.float32).min
        for tokens, mask64 in self.assignments:
            mask = F.interpolate(
                mask64.to(device=hidden_states.device, dtype=torch.float32),
                size=(height, width),
                mode="nearest",
            )
            outside = mask.reshape(-1) <= 0.5
            for token_index in tokens:
                if 0 <= int(token_index) < key_len:
                    bias[cond_index, outside, int(token_index)] = blocked
        return bias.to(dtype=hidden_states.dtype)

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        mask = attention_mask
        if self.enabled and encoder_hidden_states is not None and self.assignments:
            built = self._spatial_bias(hidden_states, encoder_hidden_states)
            if built is not None:
                mask = built
        return self.base(
            attn,
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=mask,
            temb=temb,
            *args,
            **kwargs,
        )
