"""Spatial confidence maps C in [0, 1]^[B, 1, H, W] and multi-resolution resizing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

from sketchbelief.data.preprocessing import extract_stroke_prefix, render_strokes_to_image


def exact_euclidean_distance_transform(foreground_mask: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance to the nearest True pixel.

    SciPy's EDT is the same distance as the previous separable transform, and it stays
    on CPU. The old implementation built a ``W x W`` tensor on ``cuda:0`` for every
    call, so parallel evals serialized on one GPU.
    """
    mask = np.asarray(foreground_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")
    h, w = mask.shape
    if not np.any(mask):
        return np.full((h, w), float(np.hypot(h, w)), dtype=np.float32)
    # distance_transform_edt returns distance to the nearest zero.
    return distance_transform_edt(~mask).astype(np.float32)


@dataclass(frozen=True)
class SpatialConfidenceMap:
    """Spatial confidence map C in [0, 1] with shape [B, 1, H, W] and explicit provenance."""

    tensor: torch.Tensor
    provenance: str
    metadata: Dict[str, Any]

    def __post_init__(self) -> None:
        t = self.tensor
        if t.ndim != 4 or t.shape[1] != 1:
            raise ValueError(f"SpatialConfidenceMap expects shape [B, 1, H, W], got {tuple(t.shape)}")
        if torch.isnan(t).any() or torch.isinf(t).any():
            raise ValueError("SpatialConfidenceMap contains NaN or Inf values")
        if float(t.min().item()) < -1e-6 or float(t.max().item()) > 1.0 + 1e-6:
            raise ValueError(
                f"SpatialConfidenceMap values must lie in [0, 1], got [{t.min().item()}, {t.max().item()}]"
            )
        clamped = torch.clamp(t.detach(), 0.0, 1.0)
        object.__setattr__(self, "tensor", clamped)

    @property
    def shape(self) -> torch.Size:
        return self.tensor.shape

    @classmethod
    def all_ones(
        cls,
        batch_size: int = 1,
        height: int = 512,
        width: int = 512,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "SpatialConfidenceMap":
        t = torch.ones((batch_size, 1, height, width), device=device, dtype=dtype)
        return cls(tensor=t, provenance="all_ones_baseline", metadata={})

    @classmethod
    def all_zeros(
        cls,
        batch_size: int = 1,
        height: int = 512,
        width: int = 512,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "SpatialConfidenceMap":
        t = torch.zeros((batch_size, 1, height, width), device=device, dtype=dtype)
        return cls(tensor=t, provenance="all_zeros_ablation", metadata={})

    @classmethod
    def from_sketch_distance(
        cls,
        sketch_tensor: torch.Tensor,
        sigma_px: float = 24.0,
        c_min: float = 0.15,
        stroke_threshold: float = 0.25,
        line_polarity: str = "white_on_black",
        provenance: str = "stroke_distance_heuristic",
    ) -> "SpatialConfidenceMap":
        """Construct spatial confidence map from distance to observed strokes.

        C(u, v) = c_min + (1 - c_min) * exp(-d(u, v)^2 / (2 * sigma_px^2)).
        Note: explicitly labeled as a geometric stroke-support heuristic.
        """
        if sketch_tensor.ndim == 3:
            sketch_tensor = sketch_tensor.unsqueeze(0)
        if sketch_tensor.ndim != 4:
            raise ValueError(f"Expected 3D or 4D sketch tensor, got {tuple(sketch_tensor.shape)}")
        if not (0.0 <= c_min <= 1.0):
            raise ValueError(f"c_min must be in [0, 1], got {c_min}")
        if sigma_px <= 0.0:
            raise ValueError(f"sigma_px must be > 0, got {sigma_px}")

        gray = sketch_tensor.detach().float().mean(dim=1).cpu().numpy()  # [B, H, W]
        maps = []
        for b in range(gray.shape[0]):
            fg = gray[b] >= stroke_threshold if line_polarity == "white_on_black" else gray[b] <= (1.0 - stroke_threshold)
            dist = exact_euclidean_distance_transform(fg)
            conf = c_min + (1.0 - c_min) * np.exp(-(dist * dist) / (2.0 * sigma_px * sigma_px))
            maps.append(torch.from_numpy(conf.astype(np.float32)).unsqueeze(0))

        out = torch.stack(maps, dim=0).to(device=sketch_tensor.device, dtype=sketch_tensor.dtype)
        return cls(
            tensor=out,
            provenance=provenance,
            metadata={"sigma_px": sigma_px, "c_min": c_min, "stroke_threshold": stroke_threshold},
        )

    @classmethod
    def from_stroke_prefix(
        cls,
        stroke_data: Optional[Dict[str, Any]],
        prefix_fraction: float,
        target_resolution: int = 512,
        sigma_px: float = 24.0,
        c_min: float = 0.15,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "SpatialConfidenceMap":
        """Build spatial confidence strictly from a prefix of sequential strokes."""
        prefix_data = extract_stroke_prefix(stroke_data, prefix_fraction=prefix_fraction)
        pil_prefix = render_strokes_to_image(prefix_data, line_width=4, white_on_black=True)
        pil_resized = pil_prefix.resize((target_resolution, target_resolution))
        arr = np.asarray(pil_resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
        return cls.from_sketch_distance(
            tensor,
            sigma_px=sigma_px,
            c_min=c_min,
            line_polarity="white_on_black",
            provenance=f"prefix_support_heuristic:p={prefix_fraction:.2f}",
        )

    def resize_to_feature_map(
        self,
        target_h: int,
        target_w: int,
        dtype: Optional[torch.dtype] = None,
        device: Optional[str | torch.device] = None,
    ) -> torch.Tensor:
        """Resize confidence map [B, 1, H, W] to target UNet/ControlNet feature shape."""
        if target_h <= 0 or target_w <= 0:
            raise ValueError(f"Target dimensions must be positive, got ({target_h}, {target_w})")

        target_dtype = dtype or self.tensor.dtype
        target_device = torch.device(device) if device is not None else self.tensor.device

        # Interpolate in float32 for numerical stability with float16/bfloat16 inputs.
        src = self.tensor.to(device=target_device, dtype=torch.float32)
        if src.shape[-2:] != (target_h, target_w):
            resized = F.interpolate(src, size=(target_h, target_w), mode="bilinear", align_corners=False)
        else:
            resized = src
        resized = torch.clamp(resized, 0.0, 1.0)
        if torch.isnan(resized).any() or torch.isinf(resized).any():
            raise RuntimeError("NaN or Inf encountered during confidence map resizing")
        return resized.to(dtype=target_dtype)
