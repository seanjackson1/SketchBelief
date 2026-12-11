"""Time-annealed mixture of sketch-hypothesis scores inside a frozen sampler.

The calibrated probabilities stored on a manifest are a softmax at ``T_cat``.
Those masses are peaked because that temperature was fit to identify a caption.
The sampler reads the raw cosine scores and applies its own temperature schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import torch

MIXTURE_MODES = ("mixture", "map_cold", "shuffle_scores", "uniform", "constant_hot")


def anneal_temperature(
    progress: float,
    t_hot: float,
    t_cold: float,
    u_hold: float,
    u_commit: float,
) -> float:
    """Map denoising progress u in [0, 1] to a positive temperature.

    u = 0 is the noisiest step. u = 1 is the last step.
    """
    if t_hot <= 0.0 or t_cold <= 0.0:
        raise ValueError(f"Temperatures must be positive, got T_hot={t_hot}, T_cold={t_cold}")
    if u_commit <= u_hold:
        raise ValueError(f"Expected u_commit > u_hold, got {u_hold}, {u_commit}")
    u = float(min(1.0, max(0.0, progress)))
    if u < u_hold:
        return float(t_hot)
    if u >= u_commit:
        return float(t_cold)
    frac = (u - u_hold) / (u_commit - u_hold)
    return float(t_hot + (t_cold - t_hot) * frac)


def softmax_weights(scores: torch.Tensor, temperature: float) -> torch.Tensor:
    """Temperature softmax in fp32, even when ``scores`` are fp16."""
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    logits = scores.detach().float().flatten() / float(temperature)
    logits = logits - torch.max(logits)
    weights = torch.exp(logits)
    total = torch.sum(weights)
    if float(total) <= 0.0 or not torch.isfinite(total):
        raise ValueError("Softmax produced a non-finite partition function")
    return weights / total


def prune_dust(weights: torch.Tensor, threshold: float = 0.02) -> torch.Tensor:
    """Drop masses below ``threshold`` and renormalize. Always keeps the largest mass."""
    w = weights.detach().float().flatten()
    if w.numel() == 0:
        raise ValueError("Cannot prune an empty weight vector")
    keep = w >= float(threshold)
    if not bool(torch.any(keep)):
        keep = torch.zeros_like(w, dtype=torch.bool)
        keep[int(torch.argmax(w))] = True
    pruned = torch.zeros_like(w)
    pruned[keep] = w[keep]
    total = torch.sum(pruned)
    return pruned / total


def effective_support(weights: torch.Tensor) -> float:
    """exp(Shannon entropy). A one-hot vector returns 1."""
    w = weights.detach().float().flatten()
    pos = w[w > 0.0]
    if pos.numel() == 0:
        return 0.0
    entropy = -torch.sum(pos * torch.log(pos))
    return float(torch.exp(entropy))


def mix_predictions(predictions: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Probability-weighted average of a leading batch axis. The sum is computed in fp32."""
    if predictions.ndim < 1:
        raise ValueError("predictions must have a batch axis")
    if predictions.shape[0] != weights.numel():
        raise ValueError(
            f"Batch mismatch: predictions {predictions.shape[0]} vs weights {weights.numel()}"
        )
    w = weights.detach().float().flatten()
    total = torch.sum(w)
    if float(total) <= 0.0:
        raise ValueError("Mixture weights must sum to a positive value")
    w = w / total
    mixed = torch.tensordot(w, predictions.detach().float(), dims=([0], [0]))
    return mixed.to(dtype=predictions.dtype)


def shuffle_scores(scores: torch.Tensor, seed: int) -> torch.Tensor:
    """Permute score values across a fixed hypothesis order.

    The permutation is a derangement when the scores have a unique maximum, so the
    control moves the MAP hypothesis instead of occasionally reproducing it.
    """
    base = scores.detach().float().flatten()
    n = int(base.numel())
    if n == 0:
        raise ValueError("Cannot shuffle an empty score vector")
    if n == 1:
        return base.clone()
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    perm = rng.permutation(n)
    shuffled = base[torch.as_tensor(perm, dtype=torch.long)]
    if int(torch.argmax(shuffled)) == int(torch.argmax(base)) and len(set(float(x) for x in base.tolist())) > 1:
        shuffled = torch.roll(base, shifts=1)
    return shuffled


def denoising_progress(step_index: int, num_steps: int) -> float:
    """u = 0 at the first (noisiest) step and u = 1 at the last step."""
    if num_steps <= 1:
        return 1.0
    return float(step_index) / float(num_steps - 1)


@dataclass(frozen=True)
class MixtureSchedule:
    """Free parameters of the annealed mixture. CFG and ControlNet scale are not in here."""

    mode: str = "mixture"
    t_hot: float = 0.2
    t_cold: float = 0.0313
    u_hold: float = 0.2
    u_commit: float = 0.7
    dust_threshold: float = 0.02
    collapse_neff: float = 1.05

    def __post_init__(self) -> None:
        if self.mode not in MIXTURE_MODES:
            raise ValueError(f"Unknown mixture mode {self.mode!r}. Expected one of {MIXTURE_MODES}")
        if self.t_hot <= 0.0 or self.t_cold <= 0.0:
            raise ValueError("Temperatures must be positive")
        if self.mode in {"mixture", "shuffle_scores"}:
            if not 0.0 <= self.u_hold < self.u_commit <= 1.0:
                raise ValueError(
                    f"Anneal window must satisfy 0 <= u_hold < u_commit <= 1, got {self.u_hold}, {self.u_commit}"
                )

    def temperature(self, progress: float) -> float:
        if self.mode == "map_cold":
            return float(self.t_cold)
        if self.mode in {"constant_hot", "uniform"}:
            return float(self.t_hot)
        return anneal_temperature(progress, self.t_hot, self.t_cold, self.u_hold, self.u_commit)


class BeliefGuidance:
    """Scores, temperature schedule, and the mixture of native predictions."""

    def __init__(
        self,
        scores: Sequence[float] | torch.Tensor,
        schedule: MixtureSchedule,
        shuffle_seed: int = 0,
    ) -> None:
        base = torch.as_tensor(scores, dtype=torch.float32).flatten()
        if base.numel() == 0:
            raise ValueError("BeliefGuidance requires at least one score")
        if not torch.isfinite(base).all():
            raise ValueError("Scores must be finite")
        if schedule.mode == "shuffle_scores":
            base = shuffle_scores(base, shuffle_seed)
        self.scores = base
        self.schedule = schedule

    def temperature(self, progress: float) -> float:
        return self.schedule.temperature(progress)

    def weights(self, progress: float) -> torch.Tensor:
        if self.schedule.mode == "uniform":
            n = int(self.scores.numel())
            raw = torch.full((n,), 1.0 / n, dtype=torch.float32)
        else:
            raw = softmax_weights(self.scores, self.temperature(progress))
        return prune_dust(raw, self.schedule.dust_threshold)

    def live(self, progress: float) -> Tuple[torch.Tensor, torch.Tensor, bool, float]:
        """Return live indices, renormalized live weights, collapsed flag, and N_eff."""
        weights = self.weights(progress)
        neff = effective_support(weights)
        collapsed = neff < float(self.schedule.collapse_neff) or int(torch.count_nonzero(weights)) <= 1
        if collapsed:
            index = torch.tensor([int(torch.argmax(self.scores))], dtype=torch.long)
            return index, torch.ones(1, dtype=torch.float32), True, neff
        index = torch.nonzero(weights > 0, as_tuple=False).flatten().long()
        live_w = weights[index]
        live_w = live_w / torch.sum(live_w)
        return index, live_w, False, neff

    def mix(self, predictions: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return mix_predictions(predictions, weights)


def belief_spec_from_record(
    prompts: Sequence[str],
    scores: Sequence[float],
    guidance: Mapping[str, Any],
    sample_seed: int,
) -> Dict[str, Any]:
    """Build the dict ``generate()`` reads from a config's guidance block."""
    mode = str(guidance.get("belief_sampling_mode", "mixture"))
    if mode not in MIXTURE_MODES:
        raise ValueError(f"belief_spec_from_record expected a mixture mode, got {mode!r}")
    if len(prompts) == 0 or len(prompts) != len(scores):
        raise ValueError("prompts and scores must be non-empty and the same length")
    return {
        "prompts": [str(p) for p in prompts],
        "scores": [float(s) for s in scores],
        "mode": mode,
        "t_hot": float(guidance.get("belief_t_hot", 0.2)),
        "t_cold": float(guidance.get("belief_t_cold", 0.0313)),
        "u_hold": float(guidance.get("belief_u_hold", 0.2)),
        "u_commit": float(guidance.get("belief_u_commit", 0.7)),
        "dust_threshold": float(guidance.get("belief_dust_threshold", 0.02)),
        "collapse_neff": float(guidance.get("belief_collapse_neff", 1.05)),
        "shuffle_seed": int(sample_seed),
        "residual_policy": str(guidance.get("residual_policy", "per_hypothesis")),
        "max_batch": int(guidance.get("mixture_max_batch", 6)),
    }
