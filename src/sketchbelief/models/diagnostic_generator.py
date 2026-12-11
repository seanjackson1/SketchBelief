"""PyTorch CUDA diagnostic multi-scale diffusion generator for offline verification ONLY.

Implements real PyTorch GPU reverse-diffusion steps, [uncond, cond] CFG branches,
and multi-scale ControlNet-style skip residual injection so architectural invariants,
determinism, scale-zero ablation, and pipeline end-to-end mechanics can be verified
without network access. Never used to report target-task FS-COCO results.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .base import GenerationOutput, GeneratorAdapter
from .guidance import (
    ControlNetGuidanceHook,
    GuidanceSchedule,
    apply_cfg,
    verify_descending_timesteps,
)


def _prompt_to_color_bias(prompt: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Derive a deterministic 3-channel RGB palette bias from prompt string."""
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    r = (digest[0] / 255.0) * 0.35 + 0.30
    g = (digest[1] / 255.0) * 0.35 + 0.30
    b = (digest[2] / 255.0) * 0.35 + 0.30
    return torch.tensor([r, g, b], device=device, dtype=dtype).view(1, 3, 1, 1)


def _encode_sketch_residuals(
    sketch_tensor: torch.Tensor,
    target_h: int,
    target_w: int,
) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
    """Compute multi-scale structural residuals (H/2, H/4, H/8 and mid H/8) from sketch."""
    # sketch_tensor: [B, 3, H, W] in [0, 1]
    gray = sketch_tensor.mean(dim=1, keepdim=True)  # [B, 1, H, W]
    # Smooth stroke halo + edge structure across 3 scales
    r1 = F.interpolate(gray, size=(max(1, target_h // 2), max(1, target_w // 2)), mode="bilinear", align_corners=False)
    r2 = F.interpolate(gray, size=(max(1, target_h // 4), max(1, target_w // 4)), mode="bilinear", align_corners=False)
    r3 = F.interpolate(gray, size=(max(1, target_h // 8), max(1, target_w // 8)), mode="bilinear", align_corners=False)
    # Expand to 4 channels for latent-space structural guidance compatibility
    down = (r1.repeat(1, 4, 1, 1), r2.repeat(1, 4, 1, 1), r3.repeat(1, 4, 1, 1))
    mid = r3.repeat(1, 4, 1, 1)
    return down, mid


class PyTorchCudaDiagnosticGenerator(GeneratorAdapter):
    """GPU-executable diagnostic ControlNet+CFG simulator for offline verification tests."""

    def __init__(
        self,
        device: str = "cuda:0",
        dtype: str = "float32",
        model_tag: str = "diagnostic_pytorch_controlnet_sim_v1",
    ) -> None:
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        else:
            self.device = device
        self.dtype_name = dtype
        self.model_tag = model_tag

    def _torch_dtype(self) -> torch.dtype:
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        dt = mapping.get(self.dtype_name.lower(), torch.float32)
        if self.device == "cpu" and dt == torch.float16:
            return torch.float32
        return dt

    def model_info(self) -> Dict[str, Any]:
        return {
            "backend": "diagnostic_synthetic",
            "model_id": self.model_tag,
            "revision": "local-diagnostic-v1",
            "dtype": self.dtype_name,
            "device": self.device,
            "is_target_checkpoint": False,
        }

    @torch.inference_mode()
    def generate(
        self,
        sketch: Image.Image,
        prompt: str,
        seed: int,
        config: Dict[str, Any],
        guidance_hook: Optional[ControlNetGuidanceHook] = None,
    ) -> GenerationOutput:
        t0 = time.monotonic()
        dtype = self._torch_dtype()
        dev = torch.device(self.device)

        num_steps = int(config.get("num_inference_steps", 10))
        cfg_scale = float(config.get("guidance_scale", 7.5))
        cond_scale = float(config.get("controlnet_conditioning_scale", 1.0))
        height = int(config.get("height", config.get("resolution", 512)))
        width = int(config.get("width", config.get("resolution", 512)))

        sk_rgb = sketch.convert("RGB").resize((width, height), resample=Image.Resampling.BILINEAR)
        sk_arr = np.asarray(sk_rgb, dtype=np.float32) / 255.0
        sk_tensor = torch.from_numpy(sk_arr).permute(2, 0, 1).unsqueeze(0).to(device=dev, dtype=dtype)

        lat_h = max(1, height // 8)
        lat_w = max(1, width // 8)
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        latents = torch.randn((1, 4, lat_h, lat_w), generator=gen, device=dev, dtype=dtype)

        timesteps = torch.linspace(999, 0, steps=num_steps, device=dev)
        verify_descending_timesteps(timesteps)

        do_cfg = cfg_scale > 1.0
        raw_down, raw_mid = _encode_sketch_residuals(sk_tensor, height, width)

        uncond_bias = _prompt_to_color_bias("", dev, dtype)
        cond_bias = _prompt_to_color_bias(prompt, dev, dtype)
        # Map 3-channel prompt color bias into 4-channel latent target bias
        uncond_lat_bias = torch.cat([uncond_bias, uncond_bias[:, :1]], dim=1)
        cond_lat_bias = torch.cat([cond_bias, cond_bias[:, :1]], dim=1)

        if guidance_hook is None:
            active_hook = ControlNetGuidanceHook(
                schedule=GuidanceSchedule(schedule_type="fixed", base_scale=cond_scale),
                confidence_map=None,
            )
        else:
            active_hook = guidance_hook
        active_hook.reset_logs()

        step_size = 1.0 / max(1, num_steps)
        for t in timesteps:
            if do_cfg:
                lat_in = torch.cat([latents, latents], dim=0)
                down_in = tuple(torch.cat([d, d], dim=0) for d in raw_down)
                mid_in = torch.cat([raw_mid, raw_mid], dim=0)
                bias_in = torch.cat([uncond_lat_bias, cond_lat_bias], dim=0)
            else:
                lat_in = latents
                down_in = raw_down
                mid_in = raw_mid
                bias_in = cond_lat_bias

            mod_down, mod_mid = active_hook.modulate_residuals(
                down_in, mid_in, timestep=t, is_cfg_doubled=do_cfg
            )
            # Combine multi-scale ControlNet residuals at latent resolution
            ctrl_feat = (
                F.interpolate(mod_down[0], size=(lat_h, lat_w), mode="bilinear", align_corners=False) * 0.25
                + F.interpolate(mod_down[1], size=(lat_h, lat_w), mode="bilinear", align_corners=False) * 0.35
                + mod_mid * 0.40
            )
            # Predicted noise pulls latent toward prompt bias + structural residual envelope
            noise_pred = lat_in - (bias_in - 0.5) - 1.35 * ctrl_feat
            if do_cfg:
                eps_u, eps_c = noise_pred.chunk(2)
                noise_pred = apply_cfg(eps_u, eps_c, guidance_scale=cfg_scale)
            latents = latents - step_size * noise_pred

        # Decode latent [1, 4, H/8, W/8] back to [1, 3, H, W] RGB image in [0, 1]
        rgb_lat = F.interpolate(latents[:, :3], size=(height, width), mode="bilinear", align_corners=False)
        # Add clean structural edge shading proportional to final modulated mid/down residual
        last_lambda = active_hook.step_logs[-1]["lambda_t"] if active_hook.step_logs else cond_scale
        if active_hook.confidence_map is not None:
            conf_full = active_hook.confidence_map.resize_to_feature_map(height, width, dtype=dtype, device=dev)
        else:
            conf_full = 1.0
        stroke_struct = sk_tensor * (last_lambda * conf_full)

        img_tensor = torch.clamp(0.45 + 0.30 * torch.tanh(rgb_lat) + 0.28 * stroke_struct, 0.0, 1.0)
        img_u8 = (img_tensor[0].detach().float().permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        out_img = Image.fromarray(img_u8, mode="RGB")

        elapsed = time.monotonic() - t0
        return GenerationOutput(
            image=out_img,
            metadata={
                "elapsed_seconds": round(elapsed, 4),
                "num_inference_steps": num_steps,
                "guidance_scale": cfg_scale,
                "controlnet_conditioning_scale": cond_scale,
                "seed": int(seed),
                "prompt": prompt,
                "step_logs": list(active_hook.step_logs),
            },
        )
