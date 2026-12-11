"""Batched annealed-mixture denoising for SD1.5 and SDXL scribble ControlNets.

Text embeddings are encoded once per sketch. Each step mixes the native noise
predictions of the hypotheses that survived dust pruning. When the effective
support collapses, the step is a single MAP forward.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image

from .belief_guidance import BeliefGuidance, MixtureSchedule, denoising_progress
from .guidance import apply_cfg, verify_descending_timesteps


def _encode_prompts(pipe: Any, prompts: Sequence[str], kind: str) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Encode a batch of prompts. SDXL also returns pooled embeddings."""
    prompt_list = list(prompts)
    if kind == "sd15":
        embeds, _ = pipe.encode_prompt(
            prompt=prompt_list,
            device=pipe.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )
        return embeds, None
    embeds, _, pooled, _ = pipe.encode_prompt(
        prompt=prompt_list,
        device=pipe.device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    )
    return embeds, pooled


def _added_cond(pipe: Any, pooled: torch.Tensor, height: int, width: int) -> Dict[str, torch.Tensor]:
    add_time_ids = pipe._get_add_time_ids(
        (height, width),
        (0, 0),
        (height, width),
        dtype=pooled.dtype,
        text_encoder_projection_dim=pipe.text_encoder_2.config.projection_dim,
    ).to(device=pipe.device, dtype=pooled.dtype)
    return {
        "text_embeds": pooled,
        "time_ids": add_time_ids.repeat(pooled.shape[0], 1),
    }


def _control_image(pipe: Any, sketch: Image.Image, height: int, width: int) -> torch.Tensor:
    return pipe.prepare_image(
        image=sketch,
        width=width,
        height=height,
        batch_size=1,
        num_images_per_prompt=1,
        device=pipe.device,
        dtype=pipe.controlnet.dtype,
        do_classifier_free_guidance=False,
    )


def _scale(pipe: Any, latents: torch.Tensor, batch: int, timestep: torch.Tensor) -> torch.Tensor:
    repeated = latents if batch == 1 else latents.repeat(batch, 1, 1, 1)
    return pipe.scheduler.scale_model_input(repeated, timestep)


def _latent_and_extra(
    pipe: Any,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    embeds: torch.Tensor,
    pooled: Optional[torch.Tensor],
    height: int,
    width: int,
    kind: str,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    batch = int(embeds.shape[0])
    latent_in = _scale(pipe, latents, batch, timestep)
    extra: Dict[str, Any] = {}
    if kind == "sdxl":
        if pooled is None:
            raise ValueError("SDXL mixture requires pooled text embeddings")
        extra["added_cond_kwargs"] = _added_cond(pipe, pooled, height, width)
    return latent_in, extra


def _controlnet(
    pipe: Any,
    latent_in: torch.Tensor,
    timestep: torch.Tensor,
    embeds: torch.Tensor,
    control: torch.Tensor,
    cond_scale: float,
    extra: Dict[str, Any],
) -> Tuple[Tuple[torch.Tensor, ...], Optional[torch.Tensor]]:
    batch = int(embeds.shape[0])
    ctrl = control if control.shape[0] == batch else control.repeat(batch, 1, 1, 1)
    down_out, mid_out = pipe.controlnet(
        latent_in,
        timestep,
        encoder_hidden_states=embeds,
        controlnet_cond=ctrl,
        conditioning_scale=float(cond_scale),
        return_dict=False,
        **extra,
    )
    return tuple(down_out), mid_out


def _unet(
    pipe: Any,
    latent_in: torch.Tensor,
    timestep: torch.Tensor,
    embeds: torch.Tensor,
    down: Tuple[torch.Tensor, ...],
    mid: Optional[torch.Tensor],
    extra: Dict[str, Any],
) -> torch.Tensor:
    return pipe.unet(
        latent_in,
        timestep,
        encoder_hidden_states=embeds,
        down_block_additional_residuals=down,
        mid_block_additional_residual=mid,
        return_dict=False,
        **extra,
    )[0]


def _forward(
    pipe: Any,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    embeds: torch.Tensor,
    pooled: Optional[torch.Tensor],
    control: torch.Tensor,
    cond_scale: float,
    height: int,
    width: int,
    kind: str,
    down: Optional[Tuple[torch.Tensor, ...]] = None,
    mid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run UNet, computing ControlNet residuals unless they are passed in."""
    latent_in, extra = _latent_and_extra(pipe, latents, timestep, embeds, pooled, height, width, kind)
    if down is None:
        down, mid = _controlnet(pipe, latent_in, timestep, embeds, control, cond_scale, extra)
    return _unet(pipe, latent_in, timestep, embeds, down, mid, extra)


def _slice_residual(
    down: Tuple[torch.Tensor, ...],
    mid: Optional[torch.Tensor],
    start: int,
    end: int,
) -> Tuple[Tuple[torch.Tensor, ...], Optional[torch.Tensor]]:
    sliced = tuple(block[start:end] for block in down)
    sliced_mid = None if mid is None else mid[start:end]
    return sliced, sliced_mid


def _repeat_residual(
    down: Tuple[torch.Tensor, ...],
    mid: Optional[torch.Tensor],
    copies: int,
) -> Tuple[Tuple[torch.Tensor, ...], Optional[torch.Tensor]]:
    repeated = tuple(block.repeat(copies, *([1] * (block.ndim - 1))) for block in down)
    repeated_mid = None if mid is None else mid.repeat(copies, *([1] * (mid.ndim - 1)))
    return repeated, repeated_mid


def _weighted_embed(embeds: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    w = weights.detach().float().view(-1, *([1] * (embeds.ndim - 1)))
    mixed = torch.sum(embeds.detach().float() * w, dim=0, keepdim=True)
    return mixed.to(dtype=embeds.dtype)


def _chunks(indices: torch.Tensor, size: int) -> List[torch.Tensor]:
    if size < 1:
        raise ValueError(f"max_batch must be >= 1, got {size}")
    return [indices[start : start + size] for start in range(0, int(indices.numel()), size)]


@torch.inference_mode()
def denoise_belief_mixture(
    pipe: Any,
    sketch: Image.Image,
    seed: int,
    config: Dict[str, Any],
    mixture: Dict[str, Any],
    kind: str,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Denoise one sketch under an annealed categorical mixture. Returns the image and step summary."""
    if kind not in {"sd15", "sdxl"}:
        raise ValueError(f"Unknown mixture backend {kind!r}")
    prompts = [str(p) for p in mixture["prompts"]]
    scores = [float(s) for s in mixture["scores"]]
    if len(prompts) != len(scores) or len(prompts) == 0:
        raise ValueError("belief_mixture prompts and scores must be aligned and non-empty")
    policy = str(mixture.get("residual_policy", "per_hypothesis"))
    if policy not in {"per_hypothesis", "mixed_embed", "map_text"}:
        raise ValueError(f"Unknown residual_policy {policy!r}")

    num_steps = int(config.get("num_inference_steps", 20 if kind == "sd15" else 25))
    cfg_scale = float(config.get("guidance_scale", 7.5 if kind == "sd15" else 7.0))
    cond_scale = float(config.get("controlnet_conditioning_scale", 0.65 if kind == "sd15" else 0.7))
    neg_prompt = str(config.get("negative_prompt", ""))
    height = int(config.get("resolution", 512 if kind == "sd15" else 1024))
    width = int(config.get("resolution", 512 if kind == "sd15" else 1024))
    max_batch = int(mixture.get("max_batch", 6 if kind == "sd15" else 2))
    do_cfg = cfg_scale > 1.0

    schedule = MixtureSchedule(
        mode=str(mixture.get("mode", "mixture")),
        t_hot=float(mixture.get("t_hot", 0.2)),
        t_cold=float(mixture.get("t_cold", 0.0313)),
        u_hold=float(mixture.get("u_hold", 0.2)),
        u_commit=float(mixture.get("u_commit", 0.7)),
        dust_threshold=float(mixture.get("dust_threshold", 0.02)),
        collapse_neff=float(mixture.get("collapse_neff", 1.05)),
    )
    guidance = BeliefGuidance(scores, schedule, shuffle_seed=int(mixture.get("shuffle_seed", seed)))
    cond_embeds, cond_pooled = _encode_prompts(pipe, prompts, kind)
    if do_cfg:
        uncond_embeds, uncond_pooled = _encode_prompts(pipe, [neg_prompt], kind)
    else:
        uncond_embeds, uncond_pooled = None, None

    gen_device = pipe.device if str(pipe.device).startswith("cuda") else "cpu"
    generator = torch.Generator(device=gen_device).manual_seed(int(seed))
    pipe.scheduler.set_timesteps(num_steps, device=pipe.device)
    timesteps = pipe.scheduler.timesteps
    verify_descending_timesteps(timesteps)
    latents = pipe.prepare_latents(
        1,
        pipe.unet.config.in_channels,
        height,
        width,
        cond_embeds.dtype,
        pipe.device,
        generator,
    )
    control = _control_image(pipe, sketch, height, width)
    map_index = int(torch.argmax(guidance.scores))
    step_logs: List[Dict[str, Any]] = []

    for step_index, timestep in enumerate(timesteps):
        progress = denoising_progress(step_index, len(timesteps))
        live_index, live_w, collapsed, neff = guidance.live(progress)
        temperature = guidance.temperature(progress)
        if collapsed:
            policy_step = "collapsed_map"
            live_index = torch.tensor([map_index], device=live_index.device)
            live_w = torch.ones(1, dtype=torch.float32)
        else:
            policy_step = policy

        cond_step = cond_embeds.index_select(0, live_index.to(cond_embeds.device))
        pooled_step = None if cond_pooled is None else cond_pooled.index_select(0, live_index.to(cond_pooled.device))
        noise_cond = _mixture_noise(
            pipe=pipe,
            latents=latents,
            timestep=timestep,
            cond_embeds=cond_step,
            cond_pooled=pooled_step,
            uncond_embeds=uncond_embeds,
            uncond_pooled=uncond_pooled,
            live_weights=live_w.to(device=pipe.device),
            control=control,
            cond_scale=cond_scale,
            height=height,
            width=width,
            kind=kind,
            policy=policy_step,
            max_batch=max_batch,
            guidance=guidance,
            do_cfg=do_cfg,
            cfg_scale=cfg_scale,
        )
        latents = pipe.scheduler.step(noise_cond, timestep, latents, return_dict=False)[0]
        step_logs.append(
            {
                "u": round(progress, 4),
                "temperature": round(float(temperature), 6),
                "n_eff": round(float(neff), 4),
                "n_live": int(live_index.numel()),
                "collapsed": bool(collapsed),
                "residual_policy": policy_step,
            }
        )

    if kind == "sdxl":
        vae_dtype = next(pipe.vae.parameters()).dtype
        decoded = pipe.vae.decode((latents / pipe.vae.config.scaling_factor).to(vae_dtype), return_dict=False)[0]
    else:
        decoded = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
    image = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
    collapsed_steps = sum(1 for row in step_logs if row["collapsed"])
    summary = {
        "mixture_mode": schedule.mode,
        "residual_policy": policy,
        "t_hot": schedule.t_hot,
        "t_cold": schedule.t_cold,
        "u_hold": schedule.u_hold,
        "u_commit": schedule.u_commit,
        "mean_n_eff": round(sum(row["n_eff"] for row in step_logs) / max(len(step_logs), 1), 4),
        "collapsed_fraction": round(collapsed_steps / max(len(step_logs), 1), 4),
        "map_prompt": prompts[map_index],
        "step_logs": step_logs,
    }
    return image, summary


def _mixture_noise(
    pipe: Any,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    cond_embeds: torch.Tensor,
    cond_pooled: Optional[torch.Tensor],
    uncond_embeds: Optional[torch.Tensor],
    uncond_pooled: Optional[torch.Tensor],
    live_weights: torch.Tensor,
    control: torch.Tensor,
    cond_scale: float,
    height: int,
    width: int,
    kind: str,
    policy: str,
    max_batch: int,
    guidance: BeliefGuidance,
    do_cfg: bool,
    cfg_scale: float,
) -> torch.Tensor:
    """Return the CFG-combined noise for the current latent, shape [1, C, H, W]."""
    if policy == "per_hypothesis" or policy == "collapsed_map":
        cond_noise = _per_hypothesis_noise(
            pipe, latents, timestep, cond_embeds, cond_pooled, uncond_embeds, uncond_pooled,
            control, cond_scale, height, width, kind, max_batch, do_cfg,
        )
    else:
        cond_noise = _shared_residual_noise(
            pipe, latents, timestep, cond_embeds, cond_pooled, uncond_embeds, uncond_pooled,
            live_weights, control, cond_scale, height, width, kind, policy, max_batch, do_cfg,
        )
    if not do_cfg:
        mixed = guidance.mix(cond_noise, live_weights.to(dtype=torch.float32))
        return mixed.unsqueeze(0).to(dtype=latents.dtype)
    uncond_noise, hyp_noise = cond_noise[:1], cond_noise[1:]
    mixed = guidance.mix(hyp_noise, live_weights.to(dtype=torch.float32)).unsqueeze(0)
    return apply_cfg(uncond_noise, mixed, cfg_scale).to(dtype=latents.dtype)


def _per_hypothesis_noise(
    pipe: Any,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    cond_embeds: torch.Tensor,
    cond_pooled: Optional[torch.Tensor],
    uncond_embeds: Optional[torch.Tensor],
    uncond_pooled: Optional[torch.Tensor],
    control: torch.Tensor,
    cond_scale: float,
    height: int,
    width: int,
    kind: str,
    max_batch: int,
    do_cfg: bool,
) -> torch.Tensor:
    """Noise with the unconditional row first when CFG is on, then one row per live hypothesis."""
    if do_cfg and uncond_embeds is not None and (1 + int(cond_embeds.shape[0])) <= max_batch:
        pooled = None
        if kind == "sdxl":
            if uncond_pooled is None or cond_pooled is None:
                raise ValueError("SDXL mixture requires pooled embeddings for CFG")
            pooled = torch.cat([uncond_pooled, cond_pooled], dim=0)
        return _forward(
            pipe, latents, timestep,
            torch.cat([uncond_embeds, cond_embeds], dim=0),
            pooled, control, cond_scale, height, width, kind,
        )
    parts: List[torch.Tensor] = []
    if do_cfg:
        if uncond_embeds is None:
            raise ValueError("CFG requires an unconditional embedding")
        parts.append(
            _forward(
                pipe, latents, timestep, uncond_embeds, uncond_pooled, control, cond_scale, height, width, kind
            )
        )
    cursor = 0
    while cursor < int(cond_embeds.shape[0]):
        take = min(max_batch, int(cond_embeds.shape[0]) - cursor)
        sl = slice(cursor, cursor + take)
        pooled = None if cond_pooled is None else cond_pooled[sl]
        parts.append(
            _forward(
                pipe, latents, timestep, cond_embeds[sl], pooled, control, cond_scale, height, width, kind
            )
        )
        cursor += take
    return torch.cat(parts, dim=0)


def _shared_residual_noise(
    pipe: Any,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    cond_embeds: torch.Tensor,
    cond_pooled: Optional[torch.Tensor],
    uncond_embeds: Optional[torch.Tensor],
    uncond_pooled: Optional[torch.Tensor],
    live_weights: torch.Tensor,
    control: torch.Tensor,
    cond_scale: float,
    height: int,
    width: int,
    kind: str,
    policy: str,
    max_batch: int,
    do_cfg: bool,
) -> torch.Tensor:
    if policy == "mixed_embed":
        shared = _weighted_embed(cond_embeds, live_weights)
        shared_pooled = None if cond_pooled is None else _weighted_embed(cond_pooled, live_weights)
    elif policy == "map_text":
        # The caller already ordered nothing: MAP among the live set is the heaviest live weight.
        top = int(torch.argmax(live_weights))
        shared = cond_embeds[top : top + 1]
        shared_pooled = None if cond_pooled is None else cond_pooled[top : top + 1]
    else:
        raise ValueError(f"Shared residual policy expected, got {policy!r}")

    if do_cfg:
        if uncond_embeds is None:
            raise ValueError("CFG requires an unconditional embedding")
        shared_batch = torch.cat([uncond_embeds, shared], dim=0)
        shared_pool = None
        if kind == "sdxl":
            if uncond_pooled is None or shared_pooled is None:
                raise ValueError("SDXL mixture requires pooled embeddings for CFG")
            shared_pool = torch.cat([uncond_pooled, shared_pooled], dim=0)
        latent_in, extra = _latent_and_extra(
            pipe, latents, timestep, shared_batch, shared_pool, height, width, kind
        )
        down, mid = _controlnet(pipe, latent_in, timestep, shared_batch, control, cond_scale, extra)
        down_u, mid_u = _slice_residual(down, mid, 0, 1)
        down_c, mid_c = _slice_residual(down, mid, 1, 2)
        uncond_latent, uncond_extra = _latent_and_extra(
            pipe, latents, timestep, uncond_embeds, uncond_pooled, height, width, kind
        )
        uncond_noise = _unet(pipe, uncond_latent, timestep, uncond_embeds, down_u, mid_u, uncond_extra)
    else:
        latent_in, extra = _latent_and_extra(
            pipe, latents, timestep, shared, shared_pooled, height, width, kind
        )
        down_c, mid_c = _controlnet(pipe, latent_in, timestep, shared, control, cond_scale, extra)
        uncond_noise = None

    hyp_parts: List[torch.Tensor] = []
    for chunk in _chunks(torch.arange(cond_embeds.shape[0]), max_batch):
        sl = chunk.tolist()
        take = len(sl)
        down_rep, mid_rep = _repeat_residual(down_c, mid_c, take)
        pooled = None if cond_pooled is None else cond_pooled[sl]
        hyp_parts.append(
            _forward(
                pipe, latents, timestep, cond_embeds[sl], pooled, control, cond_scale, height, width, kind,
                down=down_rep, mid=mid_rep,
            )
        )
    hyp_noise = torch.cat(hyp_parts, dim=0)
    if uncond_noise is None:
        return hyp_noise
    return torch.cat([uncond_noise, hyp_noise], dim=0)
