"""Lightweight UNet predicting per-pixel spatial confidence G_phi(S_k) in [c_min, 1]."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = min(8, out_ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpatialGateNet(nn.Module):
    """Compact 3-level UNet mapping a white-on-black sketch [B, 1, H, W] to confidence logits."""

    def __init__(self, base_ch: int = 32) -> None:
        super().__init__()
        self.enc1 = _ConvBlock(1, base_ch)
        self.enc2 = _ConvBlock(base_ch, base_ch * 2)
        self.enc3 = _ConvBlock(base_ch * 2, base_ch * 4)
        self.bottleneck = _ConvBlock(base_ch * 4, base_ch * 4)

        self.dec3 = _ConvBlock(base_ch * 8, base_ch * 2)
        self.dec2 = _ConvBlock(base_ch * 4, base_ch)
        self.dec1 = _ConvBlock(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, sketch_gray: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(sketch_gray)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)

    @torch.inference_mode()
    def predict_confidence(
        self,
        sketch_tensor: torch.Tensor,
        c_min: float = 0.15,
        off_stroke_default: float = 0.5,
        eval_resolution: int = 256,
    ) -> torch.Tensor:
        """Predict [B, 1, H, W] confidence in [c_min, 1.0] from [B, C, H, W] white-on-black sketch."""
        if sketch_tensor.ndim == 3:
            sketch_tensor = sketch_tensor.unsqueeze(0)
        orig_h, orig_w = int(sketch_tensor.shape[-2]), int(sketch_tensor.shape[-1])
        gray = sketch_tensor.float().mean(dim=1, keepdim=True)
        if (orig_h, orig_w) != (eval_resolution, eval_resolution):
            gray_in = F.interpolate(gray, size=(eval_resolution, eval_resolution), mode="bilinear", align_corners=False)
        else:
            gray_in = gray

        logits = self.forward(gray_in)
        prob = torch.sigmoid(logits)
        conf_small = float(c_min) + (1.0 - float(c_min)) * prob

        # Blend off-stroke regions toward off_stroke_default to avoid uncontrolled empty-space hallucination
        stroke_mask = (gray_in >= 0.15).float()
        conf_small = stroke_mask * conf_small + (1.0 - stroke_mask) * float(off_stroke_default)

        if (orig_h, orig_w) != (eval_resolution, eval_resolution):
            conf = F.interpolate(conf_small, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        else:
            conf = conf_small
        return torch.clamp(conf, 0.0, 1.0)


def load_spatial_gate(
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
) -> Tuple[SpatialGateNet, dict]:
    """Load a trained SpatialGateNet checkpoint."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    base_ch = int(ckpt.get("base_ch", 32))
    model = SpatialGateNet(base_ch=base_ch)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
