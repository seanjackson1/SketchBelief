"""Target-task ControlNet baseline adapter using Hugging Face Diffusers."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

import torch
from PIL import Image

from .base import GenerationOutput, GeneratorAdapter, ModelAssetUnavailableError
from .guidance import ControlNetGuidanceHook, apply_cfg, verify_descending_timesteps
from .regional_attention import RegionalCrossAttentionProcessor


class ControlNetBaselineAdapter(GeneratorAdapter):
    """Adapter for pretrained ControlNet Scribble + Stable Diffusion 1.5 inference."""

    def __init__(
        self,
        base_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5",
        controlnet_id: str = "lllyasviel/control_v11p_sd15_scribble",
        base_revision: str = "main",
        controlnet_revision: str = "main",
        device: str = "cuda:0",
        dtype: str = "float16",
        scheduler_name: str = "unipc",
        local_files_only: bool = True,
    ) -> None:
        self.base_model_id = base_model_id
        self.controlnet_id = controlnet_id
        self.base_revision = base_revision
        self.controlnet_revision = controlnet_revision
        self.device = device
        self.dtype_name = dtype
        self.scheduler_name = scheduler_name
        self.local_files_only = local_files_only
        self._pipe: Optional[Any] = None
        self._regional_processor: Optional[RegionalCrossAttentionProcessor] = None

    def _torch_dtype(self) -> torch.dtype:
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        return mapping.get(self.dtype_name.lower(), torch.float32)

    def _ensure_loaded(self) -> Any:
        if self._pipe is not None:
            return self._pipe

        try:
            import diffusers  # noqa: F401
            from diffusers import (
                ControlNetModel,
                DDIMScheduler,
                StableDiffusionControlNetPipeline,
                UniPCMultistepScheduler,
            )
        except ImportError as exc:
            raise ModelAssetUnavailableError(
                "Python package 'diffusers' is not installed in the active environment. "
                "Install target-diffusion dependencies (`pip install diffusers>=0.30.0 accelerate>=0.31.0`) "
                "and stage HF checkpoints before running ControlNetBaselineAdapter."
            ) from exc

        torch_dtype = self._torch_dtype()
        if str(self.device) == "cpu" and torch_dtype == torch.float16:
            torch_dtype = torch.float32

        try:
            controlnet = ControlNetModel.from_pretrained(
                self.controlnet_id,
                revision=self.controlnet_revision,
                torch_dtype=torch_dtype,
                local_files_only=self.local_files_only,
            )
            pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.base_model_id,
                controlnet=controlnet,
                revision=self.base_revision,
                torch_dtype=torch_dtype,
                safety_checker=None,
                local_files_only=self.local_files_only,
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelAssetUnavailableError(
                f"Failed to load pretrained checkpoints ({self.base_model_id}@{self.base_revision}, "
                f"{self.controlnet_id}@{self.controlnet_revision}, local_files_only={self.local_files_only}): {exc}"
            ) from exc

        if self.scheduler_name.lower() == "unipc":
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        elif self.scheduler_name.lower() == "ddim":
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

        pipe = pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe
        return self._pipe

    def _configure_regional(self, regional: Optional[Dict[str, Any]]) -> None:
        """Install one shared processor on the UNet and ControlNet, then set this sample's masks."""
        pipe = self._pipe
        if pipe is None:
            return
        if self._regional_processor is None:
            self._regional_processor = RegionalCrossAttentionProcessor()
            pipe.unet.set_attn_processor(self._regional_processor)
            pipe.controlnet.set_attn_processor(self._regional_processor)
        assignments = []
        if regional:
            for token_index, mask in regional.get("assignments", []):
                tensor = torch.as_tensor(mask, dtype=torch.float32, device=pipe.device).view(1, 1, 64, 64)
                assignments.append((list(token_index), tensor))
        if assignments:
            self._regional_processor.set_assignments(assignments)
        else:
            self._regional_processor.clear()

    def model_info(self) -> Dict[str, Any]:
        return {
            "backend": "diffusers_controlnet",
            "base_model_id": self.base_model_id,
            "base_revision": self.base_revision,
            "controlnet_id": self.controlnet_id,
            "controlnet_revision": self.controlnet_revision,
            "scheduler": self.scheduler_name,
            "dtype": self.dtype_name,
            "device": self.device,
            "local_files_only": self.local_files_only,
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
        pipe = self._ensure_loaded()
        t0 = time.monotonic()

        num_steps = int(config.get("num_inference_steps", 20))
        cfg_scale = float(config.get("guidance_scale", 7.5))
        cond_scale = float(config.get("controlnet_conditioning_scale", 1.0))
        neg_prompt = str(config.get("negative_prompt", ""))
        height = int(config.get("resolution", 512))
        width = int(config.get("resolution", 512))

        gen_device = self.device if str(self.device).startswith("cuda") else "cpu"
        generator = torch.Generator(device=gen_device).manual_seed(int(seed))
        if config.get("belief_mixture"):
            if guidance_hook is not None or config.get("prompt_input_ids") is not None or config.get("regional_attention"):
                raise ValueError("belief_mixture cannot be combined with a spatial gate or regional token routing")
            from .mixture_denoise import denoise_belief_mixture

            image, mix_meta = denoise_belief_mixture(pipe, sketch, seed, config, config["belief_mixture"], kind="sd15")
            elapsed = time.monotonic() - t0
            return GenerationOutput(
                image=image,
                metadata={
                    "elapsed_seconds": round(elapsed, 4),
                    "num_inference_steps": num_steps,
                    "guidance_scale": cfg_scale,
                    "controlnet_conditioning_scale": cond_scale,
                    "seed": int(seed),
                    "prompt": prompt,
                    **mix_meta,
                },
            )

        prompt_input_ids = config.get("prompt_input_ids")
        self._configure_regional(config.get("regional_attention"))

        if guidance_hook is None and prompt_input_ids is None:
            result = pipe(
                prompt=prompt,
                negative_prompt=neg_prompt if neg_prompt else None,
                image=sketch,
                num_inference_steps=num_steps,
                guidance_scale=cfg_scale,
                controlnet_conditioning_scale=cond_scale,
                height=height,
                width=width,
                generator=generator,
            )
            out_img = result.images[0]
            step_logs: list[dict[str, Any]] = []
        else:
            # Explicit custom denoising loop for per-step spatial confidence gating and CFG ordering.
            if guidance_hook is not None:
                guidance_hook.reset_logs()
            do_cfg = cfg_scale > 1.0
            if prompt_input_ids is not None:
                ids = torch.as_tensor(prompt_input_ids, device=pipe.device, dtype=torch.long).view(1, -1)
                neg_ids = pipe.tokenizer(
                    [neg_prompt] if neg_prompt else [""],
                    padding="max_length",
                    max_length=pipe.tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(pipe.device)
                prompt_embeds = pipe.text_encoder(ids)[0]
                negative_prompt_embeds = pipe.text_encoder(neg_ids)[0]
            else:
                prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
                    prompt=prompt,
                    device=pipe.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=do_cfg,
                    negative_prompt=neg_prompt if neg_prompt else None,
                )
            if do_cfg:
                prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)

            control_image = pipe.prepare_image(
                image=sketch,
                width=width,
                height=height,
                batch_size=1,
                num_images_per_prompt=1,
                device=pipe.device,
                dtype=pipe.controlnet.dtype,
                do_classifier_free_guidance=do_cfg,
            )
            pipe.scheduler.set_timesteps(num_steps, device=pipe.device)
            timesteps = pipe.scheduler.timesteps
            verify_descending_timesteps(timesteps)

            latents = pipe.prepare_latents(
                1,
                pipe.unet.config.in_channels,
                height,
                width,
                prompt_embeds.dtype,
                pipe.device,
                generator,
            )

            for t in timesteps:
                latent_model_input = torch.cat([latents] * 2) if do_cfg else latents
                latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)
                down_samples, mid_sample = pipe.controlnet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=prompt_embeds,
                    controlnet_cond=control_image,
                    conditioning_scale=1.0 if guidance_hook is not None else cond_scale,
                    return_dict=False,
                )
                if guidance_hook is not None:
                    down_samples, mid_sample = guidance_hook.modulate_residuals(
                        down_samples, mid_sample, timestep=t, is_cfg_doubled=do_cfg
                    )
                noise_pred = pipe.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=prompt_embeds,
                    down_block_additional_residuals=down_samples,
                    mid_block_additional_residual=mid_sample,
                    return_dict=False,
                )[0]
                if do_cfg:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = apply_cfg(noise_pred_uncond, noise_pred_text, cfg_scale)
                latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

            decoded = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
            out_img = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
            step_logs = list(guidance_hook.step_logs) if guidance_hook is not None else []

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
                "step_logs": step_logs,
            },
        )


class ControlNetSDXLAdapter(GeneratorAdapter):
    """Adapter for SDXL + ControlNet Scribble (e.g. xinsir/controlnet-scribble-sdxl-1.0).

    Uses bfloat16 by default on Ampere+ GPUs (e.g., RTX A6000) to avoid SDXL VAE fp16 NaNs,
    and supports both standard pipeline inference and custom residual-gating hooks.
    """

    def __init__(
        self,
        base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet_id: str = "xinsir/controlnet-scribble-sdxl-1.0",
        base_revision: str = "main",
        controlnet_revision: str = "main",
        variant: Optional[str] = "fp16",
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        scheduler_name: str = "euler",
        local_files_only: bool = True,
    ) -> None:
        self.base_model_id = base_model_id
        self.controlnet_id = controlnet_id
        self.base_revision = base_revision
        self.controlnet_revision = controlnet_revision
        self.variant = variant
        self.device = device
        self.dtype_name = dtype
        self.scheduler_name = scheduler_name
        self.local_files_only = local_files_only
        self._pipe: Optional[Any] = None

    def _torch_dtype(self) -> torch.dtype:
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        return mapping.get(self.dtype_name.lower(), torch.bfloat16)

    def _ensure_loaded(self) -> Any:
        if self._pipe is not None:
            return self._pipe
        try:
            from diffusers import (
                ControlNetModel,
                DDIMScheduler,
                DPMSolverMultistepScheduler,
                EulerDiscreteScheduler,
                StableDiffusionXLControlNetPipeline,
                UniPCMultistepScheduler,
            )
        except ImportError as exc:
            raise ModelAssetUnavailableError(f"Diffusers SDXL imports failed: {exc}") from exc

        torch_dtype = self._torch_dtype()
        if str(self.device) == "cpu" and torch_dtype in (torch.float16, torch.bfloat16):
            torch_dtype = torch.float32

        try:
            controlnet = ControlNetModel.from_pretrained(
                self.controlnet_id,
                revision=self.controlnet_revision,
                torch_dtype=torch_dtype,
                local_files_only=self.local_files_only,
            )
            pipe_kwargs: Dict[str, Any] = {
                "controlnet": controlnet,
                "revision": self.base_revision,
                "torch_dtype": torch_dtype,
                "use_safetensors": True,
                "local_files_only": self.local_files_only,
            }
            if self.variant:
                pipe_kwargs["variant"] = self.variant
            pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                self.base_model_id,
                **pipe_kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelAssetUnavailableError(
                f"Failed to load SDXL checkpoints ({self.base_model_id}, {self.controlnet_id}, "
                f"local_files_only={self.local_files_only}): {exc}"
            ) from exc

        sname = self.scheduler_name.lower()
        if sname == "unipc":
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        elif sname == "dpm":
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
        elif sname == "ddim":
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        elif sname == "euler":
            pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

        # Upcast VAE to float32 if running fp16 to prevent NaN decoding artifacts
        if torch_dtype == torch.float16:
            pipe.vae.to(dtype=torch.float32)

        pipe = pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe
        return self._pipe

    def model_info(self) -> Dict[str, Any]:
        return {
            "backend": "diffusers_controlnet_sdxl",
            "base_model_id": self.base_model_id,
            "base_revision": self.base_revision,
            "controlnet_id": self.controlnet_id,
            "controlnet_revision": self.controlnet_revision,
            "variant": self.variant,
            "scheduler": self.scheduler_name,
            "dtype": self.dtype_name,
            "device": self.device,
            "local_files_only": self.local_files_only,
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
        pipe = self._ensure_loaded()
        t0 = time.monotonic()

        num_steps = int(config.get("num_inference_steps", 25))
        cfg_scale = float(config.get("guidance_scale", 7.0))
        cond_scale = float(config.get("controlnet_conditioning_scale", 0.7))
        neg_prompt = str(config.get("negative_prompt", ""))
        height = int(config.get("resolution", 1024))
        width = int(config.get("resolution", 1024))

        gen_device = self.device if str(self.device).startswith("cuda") else "cpu"
        generator = torch.Generator(device=gen_device).manual_seed(int(seed))

        if config.get("belief_mixture"):
            if guidance_hook is not None:
                raise ValueError("belief_mixture cannot be combined with a spatial gate")
            from .mixture_denoise import denoise_belief_mixture

            image, mix_meta = denoise_belief_mixture(pipe, sketch, seed, config, config["belief_mixture"], kind="sdxl")
            elapsed = time.monotonic() - t0
            return GenerationOutput(
                image=image,
                metadata={
                    "elapsed_seconds": round(elapsed, 4),
                    "num_inference_steps": num_steps,
                    "guidance_scale": cfg_scale,
                    "controlnet_conditioning_scale": cond_scale,
                    "resolution": height,
                    "seed": int(seed),
                    "prompt": prompt,
                    **mix_meta,
                },
            )

        if guidance_hook is None:
            result = pipe(
                prompt=prompt,
                negative_prompt=neg_prompt if neg_prompt else None,
                image=sketch,
                num_inference_steps=num_steps,
                guidance_scale=cfg_scale,
                controlnet_conditioning_scale=cond_scale,
                height=height,
                width=width,
                generator=generator,
            )
            out_img = result.images[0]
            step_logs: list[dict[str, Any]] = []
        else:
            guidance_hook.reset_logs()
            do_cfg = cfg_scale > 1.0
            (
                prompt_embeds,
                negative_prompt_embeds,
                pooled_prompt_embeds,
                negative_pooled_prompt_embeds,
            ) = pipe.encode_prompt(
                prompt=prompt,
                device=pipe.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=do_cfg,
                negative_prompt=neg_prompt if neg_prompt else None,
            )
            control_image = pipe.prepare_image(
                image=sketch,
                width=width,
                height=height,
                batch_size=1,
                num_images_per_prompt=1,
                device=pipe.device,
                dtype=pipe.controlnet.dtype,
                do_classifier_free_guidance=do_cfg,
            )
            pipe.scheduler.set_timesteps(num_steps, device=pipe.device)
            timesteps = pipe.scheduler.timesteps
            verify_descending_timesteps(timesteps)

            latents = pipe.prepare_latents(
                1,
                pipe.unet.config.in_channels,
                height,
                width,
                prompt_embeds.dtype,
                pipe.device,
                generator,
            )
            add_time_ids = pipe._get_add_time_ids(
                (height, width),
                (0, 0),
                (height, width),
                dtype=prompt_embeds.dtype,
                text_encoder_projection_dim=pipe.text_encoder_2.config.projection_dim,
            ).to(pipe.device)
            add_text_embeds = pooled_prompt_embeds
            if do_cfg:
                prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
                add_text_embeds = torch.cat([negative_pooled_prompt_embeds, add_text_embeds], dim=0)
                add_time_ids = torch.cat([add_time_ids, add_time_ids], dim=0)
            added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}

            for t in timesteps:
                latent_model_input = torch.cat([latents] * 2) if do_cfg else latents
                latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)
                down_samples, mid_sample = pipe.controlnet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=prompt_embeds,
                    controlnet_cond=control_image,
                    conditioning_scale=1.0,
                    added_cond_kwargs=added_cond_kwargs,
                    return_dict=False,
                )
                down_samples, mid_sample = guidance_hook.modulate_residuals(
                    down_samples, mid_sample, timestep=t, is_cfg_doubled=do_cfg
                )
                noise_pred = pipe.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=prompt_embeds,
                    down_block_additional_residuals=down_samples,
                    mid_block_additional_residual=mid_sample,
                    added_cond_kwargs=added_cond_kwargs,
                    return_dict=False,
                )[0]
                if do_cfg:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = apply_cfg(noise_pred_uncond, noise_pred_text, cfg_scale)
                latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

            vae_dtype = next(pipe.vae.parameters()).dtype
            decoded = pipe.vae.decode((latents / pipe.vae.config.scaling_factor).to(vae_dtype), return_dict=False)[0]
            out_img = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
            step_logs = list(guidance_hook.step_logs)

        elapsed = time.monotonic() - t0
        return GenerationOutput(
            image=out_img,
            metadata={
                "elapsed_seconds": round(elapsed, 4),
                "num_inference_steps": num_steps,
                "guidance_scale": cfg_scale,
                "controlnet_conditioning_scale": cond_scale,
                "resolution": height,
                "seed": int(seed),
                "prompt": prompt,
                "step_logs": step_logs,
            },
        )
