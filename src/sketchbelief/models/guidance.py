"""Diffusion guidance schedules, ControlNet residual gating, and CFG utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch

from sketchbelief.beliefs.spatial import SpatialConfidenceMap


ScheduleType = Literal["fixed", "linear_decay", "cosine_decay", "early_structural", "hard_cutoff"]


def verify_descending_timesteps(timesteps: Sequence[float | int | torch.Tensor]) -> List[float]:
    """Verify diffusion timesteps proceed from high noise to low noise (descending)."""
    vals = [float(t.item() if isinstance(t, torch.Tensor) else t) for t in timesteps]
    if not vals:
        raise ValueError("Timestep sequence cannot be empty")
    for idx in range(len(vals) - 1):
        if vals[idx] < vals[idx + 1]:
            raise ValueError(
                f"Timesteps must be ordered high-noise to low-noise (descending); "
                f"found t[{idx}]={vals[idx]} < t[{idx + 1}]={vals[idx + 1]}"
            )
    return vals


def apply_cfg(
    noise_pred_uncond: torch.Tensor,
    noise_pred_cond: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    """Apply standard classifier-free guidance: eps_u + w * (eps_c - eps_u)."""
    if noise_pred_uncond.shape != noise_pred_cond.shape:
        raise ValueError(
            f"CFG branch shape mismatch: uncond={tuple(noise_pred_uncond.shape)} "
            f"vs cond={tuple(noise_pred_cond.shape)}"
        )
    return noise_pred_uncond + float(guidance_scale) * (noise_pred_cond - noise_pred_uncond)


def compute_gate_boundary_regularizer(
    confidence_tensor: torch.Tensor,
    low_margin: float = 0.05,
    high_margin: float = 0.95,
) -> torch.Tensor:
    """Weak regularizer discouraging spatial confidence gates from collapsing uniformly to 0 or 1."""
    c = confidence_tensor.float()
    collapse_low = torch.relu(float(low_margin) - c) ** 2
    collapse_high = torch.relu(c - float(high_margin)) ** 2
    return (collapse_low + collapse_high).mean()


@dataclass(frozen=True)
class GuidanceSchedule:
    """Scalar ControlNet residual schedule lambda(t) parameterized by actual diffusion timestep t."""

    schedule_type: ScheduleType = "fixed"
    base_scale: float = 1.0
    min_scale: float = 0.0
    t_max: float = 999.0
    t_min: float = 0.0
    cutoff_fraction: float = 0.6

    def __post_init__(self) -> None:
        if self.t_max <= self.t_min:
            raise ValueError(f"Expected t_max > t_min, got t_max={self.t_max}, t_min={self.t_min}")
        if self.base_scale < 0.0 or self.min_scale < 0.0:
            raise ValueError("Guidance scales must be nonnegative")
        if not (0.0 < self.cutoff_fraction <= 1.0):
            raise ValueError(f"cutoff_fraction must be in (0, 1], got {self.cutoff_fraction}")

    def progress_at(self, timestep: float | int | torch.Tensor) -> float:
        """Map diffusion timestep t (t_max -> t_min) to denoising progress u in [0, 1]."""
        t_val = float(timestep.item() if isinstance(timestep, torch.Tensor) else timestep)
        u = 1.0 - (t_val - self.t_min) / (self.t_max - self.t_min)
        return float(min(1.0, max(0.0, u)))

    def scale_at(self, timestep: float | int | torch.Tensor) -> float:
        """Compute scalar ControlNet conditioning scale lambda(t) at timestep t."""
        if self.schedule_type == "fixed":
            return float(self.base_scale)
        u = self.progress_at(timestep)
        if self.schedule_type == "linear_decay":
            return float(self.base_scale + (self.min_scale - self.base_scale) * u)
        if self.schedule_type == "cosine_decay":
            return float(self.min_scale + 0.5 * (self.base_scale - self.min_scale) * (1.0 + math.cos(math.pi * u)))
        if self.schedule_type == "early_structural":
            if u <= self.cutoff_fraction:
                return float(self.base_scale)
            tail_u = (u - self.cutoff_fraction) / max(1.0 - self.cutoff_fraction, 1e-8)
            return float(
                self.min_scale + 0.5 * (self.base_scale - self.min_scale) * (1.0 + math.cos(math.pi * tail_u))
            )
        if self.schedule_type == "hard_cutoff":
            return float(self.base_scale) if u <= self.cutoff_fraction else float(self.min_scale)
        raise ValueError(f"Unsupported schedule_type: {self.schedule_type}")


@dataclass
class ControlNetGuidanceHook:
    """Multi-scale ControlNet residual gating hook preserving CFG [uncond, cond] branch ordering."""

    schedule: GuidanceSchedule = field(default_factory=GuidanceSchedule)
    confidence_map: Optional[SpatialConfidenceMap] = None
    gate_uncond_branch: bool = True
    step_logs: List[Dict[str, Any]] = field(default_factory=list)

    def reset_logs(self) -> None:
        self.step_logs.clear()

    def _gate_tensor(
        self,
        residual: torch.Tensor,
        lambda_t: float,
        is_cfg_doubled: bool,
    ) -> torch.Tensor:
        if self.confidence_map is None:
            return residual * lambda_t

        h_l, w_l = int(residual.shape[-2]), int(residual.shape[-1])
        conf_l = self.confidence_map.resize_to_feature_map(
            target_h=h_l,
            target_w=w_l,
            dtype=residual.dtype,
            device=residual.device,
        )  # [B, 1, H_l, W_l]
        b_map = int(conf_l.shape[0])
        b_res = int(residual.shape[0])

        if is_cfg_doubled and b_res == 2 * b_map:
            if self.gate_uncond_branch:
                conf_branch = torch.cat([conf_l, conf_l], dim=0)
            else:
                ones = torch.ones_like(conf_l)
                conf_branch = torch.cat([ones, conf_l], dim=0)
        elif b_res == b_map:
            conf_branch = conf_l
        else:
            raise ValueError(
                f"Batch mismatch between residual (B={b_res}) and confidence_map (B={b_map}, cfg_doubled={is_cfg_doubled})"
            )

        gated = residual * (lambda_t * conf_branch)
        if torch.isnan(gated).any() or torch.isinf(gated).any():
            raise RuntimeError("NaN or Inf encountered in ControlNet residual gating")
        return gated

    def modulate_residuals(
        self,
        down_block_res_samples: Sequence[torch.Tensor],
        mid_block_res_sample: torch.Tensor,
        timestep: float | int | torch.Tensor,
        is_cfg_doubled: bool = True,
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        """Modulate ControlNet down/mid skip residuals at timestep t."""
        lambda_t = self.schedule.scale_at(timestep)
        mod_down = tuple(
            self._gate_tensor(res, lambda_t=lambda_t, is_cfg_doubled=is_cfg_doubled)
            for res in down_block_res_samples
        )
        mod_mid = self._gate_tensor(
            mid_block_res_sample, lambda_t=lambda_t, is_cfg_doubled=is_cfg_doubled
        )

        conf_stats = (
            {
                "mean": float(self.confidence_map.tensor.mean().item()),
                "min": float(self.confidence_map.tensor.min().item()),
                "max": float(self.confidence_map.tensor.max().item()),
                "provenance": self.confidence_map.provenance,
            }
            if self.confidence_map is not None
            else {"mean": 1.0, "min": 1.0, "max": 1.0, "provenance": "none"}
        )
        self.step_logs.append(
            {
                "timestep": float(timestep.item() if isinstance(timestep, torch.Tensor) else timestep),
                "progress": self.schedule.progress_at(timestep),
                "lambda_t": lambda_t,
                "confidence": conf_stats,
            }
        )
        return mod_down, mod_mid
