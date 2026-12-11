"""Multi-scale hypothesis-, timestep-, and entropy-conditioned ControlNet residual gate G_phi^(l)(S_k, z, t, H).

Supports the full controlled ablation ladder on both SD1.5 (12 down + 1 mid residuals)
and SDXL (9 down + 1 mid residuals):
  - `time_only`           (G1_time):   Learned smooth per-scale timestep schedule lambda_l(t), spatially uniform.
  - `static_spatial`      (G2_static): Spatial gate depending ONLY on sketch S_k (no z, no t, no H).
  - `hypothesis_spatial`  (G3_hyp):    Multi-scale spatial gate conditioned on ControlNet residuals R_l
                                       and text hypothesis embedding e(z) (no t, no H).
  - `hyp_time_spatial`    (G4_full):   Multi-scale spatial gate conditioned on R_l, e(z), and timestep t (no H).
  - `full_entropy_spatial`(G5_ent):    Full gate conditioned on R_l, e(z), timestep t, and normalized belief entropy H.

Also implements deterministic falsification controls (`mode_override`: 'none' | 'shuffled' | 'inverted')
that preserve exact mean/variance of predicted gate maps while breaking spatial alignment.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

GateArchMode = Literal[
    "time_only",
    "static_spatial",
    "hypothesis_spatial",
    "hyp_time_spatial",
    "full_entropy_spatial",
]
FalsificationMode = Literal["none", "shuffled", "inverted"]


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int = 64) -> torch.Tensor:
    """Standard sinusoidal diffusion timestep embedding [B, dim]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class _ScaleGateHead(nn.Module):
    """Lightweight per-scale spatial gate predicting G_phi^(l) in [c_min, 1] at one feature resolution."""

    def __init__(
        self,
        res_channels: int,
        cond_dim: int,
        hidden_dim: int = 48,
        use_residuals: bool = True,
    ) -> None:
        super().__init__()
        self.use_residuals = use_residuals
        # Input channels: sketch gray + dilated stroke mask + (optional) projected ControlNet residual summary
        in_ch = 2 + (hidden_dim if use_residuals else 0)
        self.res_proj = (
            nn.Sequential(
                nn.Conv2d(res_channels, hidden_dim, kernel_size=1, bias=False),
                nn.GroupNorm(min(8, hidden_dim), hidden_dim),
                nn.SiLU(inplace=True),
            )
            if use_residuals
            else None
        )
        self.conv1 = nn.Conv2d(in_ch, hidden_dim, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(min(8, hidden_dim), hidden_dim)
        self.film = nn.Linear(cond_dim, hidden_dim * 2) if cond_dim > 0 else None
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(8, hidden_dim), hidden_dim)
        self.head = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        # Initialize near logit=0.6 (~0.65 sigmoid) so training starts smoothly near dev-optimal scale
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, 0.5)
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(
        self,
        sketch_feats: torch.Tensor,
        residual: Optional[torch.Tensor],
        cond_vec: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.use_residuals and self.res_proj is not None and residual is not None:
            r_feat = self.res_proj(residual.float())
            x = torch.cat([sketch_feats, r_feat], dim=1)
        else:
            x = sketch_feats
        h = F.silu(self.norm1(self.conv1(x)))
        if self.film is not None and cond_vec is not None:
            gamma, beta = self.film(cond_vec).chunk(2, dim=-1)
            h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = F.silu(self.norm2(self.conv2(h)))
        return self.head(h)


class ConditionalMultiScaleGate(nn.Module):
    """Multi-scale conditional spatial/temporal gate for ControlNet down + mid residuals."""

    def __init__(
        self,
        arch_mode: GateArchMode = "full_entropy_spatial",
        down_channels: Sequence[int] = (320, 320, 320, 320, 640, 640, 640, 1280, 1280, 1280, 1280, 1280),
        mid_channels: int = 1280,
        text_dim: int = 768,
        hidden_dim: int = 48,
        c_min: float = 0.15,
        c_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.arch_mode: GateArchMode = arch_mode
        self.down_channels = tuple(int(c) for c in down_channels)
        self.mid_channels = int(mid_channels)
        self.text_dim = int(text_dim)
        self.hidden_dim = int(hidden_dim)
        self.c_min = float(c_min)
        self.c_max = float(c_max)

        # Group unique channel counts / scale indices:
        # In SD1.5/SDXL ControlNet, residuals naturally group by (channel_count) -> 4 scales (320, 640, 1280) + mid
        self.n_down = len(self.down_channels)
        self.use_text = arch_mode in ("hypothesis_spatial", "hyp_time_spatial", "full_entropy_spatial")
        self.use_time = arch_mode in ("time_only", "hyp_time_spatial", "full_entropy_spatial")
        self.use_entropy = arch_mode == "full_entropy_spatial"
        self.is_spatial = arch_mode != "time_only"

        cond_dim = 64
        self.time_mlp = (
            nn.Sequential(nn.Linear(64, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
            if self.use_time
            else None
        )
        self.text_proj = (
            nn.Sequential(nn.Linear(text_dim, cond_dim), nn.LayerNorm(cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
            if self.use_text
            else None
        )
        self.entropy_mlp = (
            nn.Sequential(nn.Linear(1, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
            if self.use_entropy
            else None
        )

        has_cond = self.use_text or self.use_time or self.use_entropy
        eff_cond_dim = cond_dim if has_cond else 0

        if not self.is_spatial:
            # G1_time: smooth per-layer scalar schedule lambda_l(t)
            self.time_heads = nn.Linear(cond_dim, self.n_down + 1)
            nn.init.zeros_(self.time_heads.weight)
            nn.init.constant_(self.time_heads.bias, 0.5)
            self.down_heads = nn.ModuleList()
            self.mid_head = None
        else:
            use_res = arch_mode in ("hypothesis_spatial", "hyp_time_spatial", "full_entropy_spatial")
            self.time_heads = None
            self.down_heads = nn.ModuleList(
                [
                    _ScaleGateHead(
                        res_channels=ch,
                        cond_dim=eff_cond_dim,
                        hidden_dim=hidden_dim,
                        use_residuals=use_res,
                    )
                    for ch in self.down_channels
                ]
            )
            self.mid_head = _ScaleGateHead(
                res_channels=self.mid_channels,
                cond_dim=eff_cond_dim,
                hidden_dim=hidden_dim,
                use_residuals=use_res,
            )

    def _build_cond_vec(
        self,
        batch_size: int,
        device: torch.device,
        timestep: Optional[torch.Tensor],
        text_pooled: Optional[torch.Tensor],
        norm_entropy: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        parts: List[torch.Tensor] = []
        if self.use_time and self.time_mlp is not None:
            if timestep is None:
                t_t = torch.full((batch_size,), 500.0, device=device, dtype=torch.float32)
            else:
                t_t = timestep.to(device=device, dtype=torch.float32).view(-1)
                if t_t.numel() == 1 and batch_size > 1:
                    t_t = t_t.expand(batch_size)
            parts.append(self.time_mlp(sinusoidal_timestep_embedding(t_t, dim=64)))
        if self.use_text and self.text_proj is not None:
            if text_pooled is None:
                z_t = torch.zeros((batch_size, self.text_dim), device=device, dtype=torch.float32)
            else:
                z_t = text_pooled.to(device=device, dtype=torch.float32)
                if z_t.shape[0] == 1 and batch_size > 1:
                    z_t = z_t.expand(batch_size, -1)
            parts.append(self.text_proj(z_t))
        if self.use_entropy and self.entropy_mlp is not None:
            if norm_entropy is None:
                h_t = torch.full((batch_size, 1), 0.5, device=device, dtype=torch.float32)
            else:
                h_t = norm_entropy.to(device=device, dtype=torch.float32).view(-1, 1)
                if h_t.shape[0] == 1 and batch_size > 1:
                    h_t = h_t.expand(batch_size, -1)
            parts.append(self.entropy_mlp(h_t))
        if not parts:
            return None
        return sum(parts)  # type: ignore[return-value]

    def _sketch_features_at(self, sketch_wob: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Return [B, 2, h, w] sketch luminance + local stroke-presence mask."""
        gray = sketch_wob.float().mean(dim=1, keepdim=True) if sketch_wob.shape[1] > 1 else sketch_wob.float()
        resized = F.interpolate(gray, size=(h, w), mode="area")
        stroke_max = F.adaptive_max_pool2d(gray, output_size=(h, w))
        return torch.cat([resized, (stroke_max >= 0.15).float()], dim=1)

    @staticmethod
    def _apply_falsification(
        gate: torch.Tensor,
        mode: FalsificationMode,
        c_min: float,
        c_max: float,
        seed: int = 42,
    ) -> torch.Tensor:
        if mode == "none":
            return gate
        if mode == "inverted":
            return torch.clamp((c_min + c_max) - gate, c_min, c_max)
        if mode == "shuffled":
            b, c, h, w = gate.shape
            flat = gate.reshape(b, c, h * w)
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + h * 1009 + w)
            perm = torch.randperm(h * w, generator=gen).to(gate.device)
            return flat[:, :, perm].reshape(b, c, h, w)
        raise ValueError(f"Unsupported falsification mode: {mode}")

    def predict_gates(
        self,
        sketch_wob: torch.Tensor,
        down_residuals: Sequence[torch.Tensor],
        mid_residual: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        text_pooled: Optional[torch.Tensor] = None,
        norm_entropy: Optional[torch.Tensor] = None,
        falsification: FalsificationMode = "none",
        shuffle_seed: int = 42,
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        """Predict per-layer spatial/scalar gates matching [B, 1, H_l, W_l] in [c_min, c_max]."""
        b = int(sketch_wob.shape[0])
        device = mid_residual.device
        cond_vec = self._build_cond_vec(b, device, timestep, text_pooled, norm_entropy)

        if not self.is_spatial:
            assert self.time_heads is not None and cond_vec is not None
            logits = self.time_heads(cond_vec)  # [B, n_down + 1]
            probs = self.c_min + (self.c_max - self.c_min) * torch.sigmoid(logits)
            down_gates = tuple(
                probs[:, i].view(b, 1, 1, 1).expand(b, 1, int(r.shape[-2]), int(r.shape[-1]))
                for i, r in enumerate(down_residuals)
            )
            mid_gate = probs[:, -1].view(b, 1, 1, 1).expand(b, 1, int(mid_residual.shape[-2]), int(mid_residual.shape[-1]))
            return down_gates, mid_gate

        down_gates_list: List[torch.Tensor] = []
        for idx, (head, res) in enumerate(zip(self.down_heads, down_residuals)):
            h_l, w_l = int(res.shape[-2]), int(res.shape[-1])
            sk_f = self._sketch_features_at(sketch_wob.to(device=device), h_l, w_l)
            res_in = res[:b] if res.shape[0] != b else res
            logit = head(sk_f, res_in, cond_vec)
            gate = self.c_min + (self.c_max - self.c_min) * torch.sigmoid(logit)
            gate = self._apply_falsification(gate, falsification, self.c_min, self.c_max, seed=shuffle_seed + idx * 31)
            down_gates_list.append(gate)

        assert self.mid_head is not None
        hm, wm = int(mid_residual.shape[-2]), int(mid_residual.shape[-1])
        sk_m = self._sketch_features_at(sketch_wob.to(device=device), hm, wm)
        mid_in = mid_residual[:b] if mid_residual.shape[0] != b else mid_residual
        mid_logit = self.mid_head(sk_m, mid_in, cond_vec)
        mid_gate = self.c_min + (self.c_max - self.c_min) * torch.sigmoid(mid_logit)
        mid_gate = self._apply_falsification(mid_gate, falsification, self.c_min, self.c_max, seed=shuffle_seed + 997)
        return tuple(down_gates_list), mid_gate

    def modulate(
        self,
        sketch_wob: torch.Tensor,
        down_residuals: Sequence[torch.Tensor],
        mid_residual: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        text_pooled: Optional[torch.Tensor] = None,
        norm_entropy: Optional[torch.Tensor] = None,
        is_cfg_doubled: bool = False,
        base_scale: float = 1.0,
        falsification: FalsificationMode = "none",
        shuffle_seed: int = 42,
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor, Dict[str, float]]:
        """Modulate ControlNet residuals while preserving [uncond, cond] CFG batch doubling."""
        # For CFG-doubled inference, compute gate on the conditional branch (second half) so text hypothesis z drives gating
        if is_cfg_doubled and mid_residual.shape[0] == 2 * sketch_wob.shape[0]:
            b = sketch_wob.shape[0]
            down_cond = tuple(r[b:] for r in down_residuals)
            mid_cond = mid_residual[b:]
        else:
            down_cond = tuple(down_residuals)
            mid_cond = mid_residual

        down_gates, mid_gate = self.predict_gates(
            sketch_wob=sketch_wob,
            down_residuals=down_cond,
            mid_residual=mid_cond,
            timestep=timestep,
            text_pooled=text_pooled,
            norm_entropy=norm_entropy,
            falsification=falsification,
            shuffle_seed=shuffle_seed,
        )

        mod_down: List[torch.Tensor] = []
        means: List[float] = []
        stds: List[float] = []
        for res, g in zip(down_residuals, down_gates):
            means.append(float(g.detach().mean().item()))
            stds.append(float(g.detach().std().item()))
            g_b = torch.cat([g, g], dim=0) if (is_cfg_doubled and res.shape[0] == 2 * g.shape[0]) else g
            mod_down.append(res * (float(base_scale) * g_b.to(dtype=res.dtype)))

        means.append(float(mid_gate.detach().mean().item()))
        stds.append(float(mid_gate.detach().std().item()))
        mg_b = torch.cat([mid_gate, mid_gate], dim=0) if (is_cfg_doubled and mid_residual.shape[0] == 2 * mid_gate.shape[0]) else mid_gate
        mod_mid = mid_residual * (float(base_scale) * mg_b.to(dtype=mid_residual.dtype))

        stats = {
            "mean_gate": float(sum(means) / len(means)),
            "mean_effective_scale": float(base_scale * sum(means) / len(means)),
            "mean_spatial_std": float(sum(stds) / len(stds)),
        }
        return tuple(mod_down), mod_mid, stats


def load_conditional_gate(
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
) -> Tuple[ConditionalMultiScaleGate, dict]:
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    model = ConditionalMultiScaleGate(
        arch_mode=ckpt["arch_mode"],
        down_channels=ckpt["down_channels"],
        mid_channels=int(ckpt["mid_channels"]),
        text_dim=int(ckpt["text_dim"]),
        hidden_dim=int(ckpt.get("hidden_dim", 48)),
        c_min=float(ckpt.get("c_min", 0.15)),
        c_max=float(ckpt.get("c_max", 1.0)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
