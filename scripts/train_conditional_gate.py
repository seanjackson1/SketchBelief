#!/usr/bin/env python3
"""Train ConditionalMultiScaleGate G_phi^(l)(S_k, z, t, H) with the faithfulness-preserving composite objective.

Composite loss on FS-COCO `train` (7,000 pairs) with random stroke-prefix augmentation (25-100%):
  L_gate = L_diff + alpha_struct * L_struct(x0_hat, S_k) + alpha_sem * L_sem(x0_hat, S_k) + alpha_reg * L_reg(G_phi)

where for low/mid noise steps (t <= 450):
  - L_diff: standard noise-prediction MSE (teaches conflict relaxation for photorealistic synthesis of I).
  - L_struct: tolerance-aware soft Sobel edge recall (F.max_pool2d(E(x0_hat), 2*tau+1)) on foreground sketch
    pixels S_k, preventing gate collapse while allowing freehand jitter within tau px.
  - L_sem: 1 - cos(f_img(x0_hat), f_sk(S_k)) using our frozen train-only fine-tuned CLIP-L/14@336 encoder.
  - L_reg: boundary regularizer + soft mean-budget anchor around target_gate_mean (e.g. 0.65) so the gate
    learns spatial/temporal/semantic allocation rather than drifting as a global scalar.

Supports the full component ablation ladder:
  - time_only            (G1_time)
  - static_spatial       (G2_static)
  - hypothesis_spatial   (G3_hyp)
  - hyp_time_spatial     (G4_full)
  - full_entropy_spatial (G5_ent)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import ControlNetModel, DDPMScheduler, UNet2DConditionModel, AutoencoderKL
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPTextModel, CLIPTokenizer

from sketchbelief.data import (
    ManifestRecord,
    extract_stroke_prefix,
    load_stroke_data,
    preprocess_reference_image,
    preprocess_sketch,
    read_manifest,
)
from sketchbelief.data.preprocessing import render_strokes_to_image
from sketchbelief.models.conditional_gate import ConditionalMultiScaleGate, GateArchMode
from sketchbelief.models.guidance import compute_gate_boundary_regularizer
from sketchbelief.utils import append_compute_log, set_deterministic_mode


def _sobel_soft_edge(img_01: torch.Tensor) -> torch.Tensor:
    """Differentiable normalized Sobel gradient magnitude [B, 1, H, W] in [0, 1]."""
    gray = 0.299 * img_01[:, 0:1] + 0.587 * img_01[:, 1:2] + 0.114 * img_01[:, 2:3]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img_01.device, dtype=torch.float32).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=img_01.device, dtype=torch.float32).view(1, 1, 3, 3)
    gx = F.conv2d(gray.float(), kx, padding=1)
    gy = F.conv2d(gray.float(), ky, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    max_m = mag.amax(dim=(2, 3), keepdim=True).clamp_min(1e-4)
    return torch.clamp(mag / max_m, 0.0, 1.0)


class FSCOCOGateDataset(Dataset):
    """Dataset yielding (sketch_wob [3,H,W], photo_m11 [3,H,W], caption, norm_entropy)."""

    def __init__(
        self,
        records: List[ManifestRecord],
        data_root: Path,
        resolution: int = 512,
        prefix_aug: bool = True,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.data_root = data_root
        self.resolution = resolution
        self.prefix_aug = prefix_aug
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, float]:
        rec = self.records[idx]
        frac = 1.0
        if self.prefix_aug and self.rng.random() < 0.5:
            frac = float(self.rng.choice((0.25, 0.50, 0.75)))

        if frac < 0.999 and rec.stroke_path:
            spath = Path(rec.stroke_path)
            if not spath.is_absolute():
                spath = (self.data_root / spath).resolve()
            if spath.exists():
                sdata = load_stroke_data(spath)
                pref = extract_stroke_prefix(sdata, prefix_fraction=frac)
                raw_img = render_strokes_to_image(pref, line_width=2, white_on_black=True)
                _, sk_t, _ = preprocess_sketch(
                    raw_img,
                    resolution=self.resolution,
                    line_polarity="white_on_black",
                    pad_mode="letterbox",
                    source_polarity="white_on_black",
                )
            else:
                frac = 1.0
        if frac >= 0.999 or not rec.stroke_path:
            sk_path = Path(rec.sketch_path)
            if not sk_path.is_absolute():
                sk_path = (self.data_root / sk_path).resolve()
            _, sk_t, _ = preprocess_sketch(
                sk_path,
                resolution=self.resolution,
                line_polarity="white_on_black",
                pad_mode="letterbox",
                source_polarity="auto",
            )

        im_path = Path(rec.image_path)
        if not im_path.is_absolute():
            im_path = (self.data_root / im_path).resolve()
        _, im_t, _ = preprocess_reference_image(im_path, resolution=self.resolution, pad_mode="letterbox")
        im_m11 = im_t * 2.0 - 1.0
        cap = rec.captions[0] if rec.captions else "a natural scene"
        # Proxy normalized entropy increases for partial prefixes (0.25 -> ~0.85, 1.0 -> ~0.45)
        ent = float(np.clip(1.0 - 0.5 * frac + self.rng.normal(0.0, 0.08), 0.1, 0.95))
        return sk_t, im_m11, cap, ent


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ConditionalMultiScaleGate with composite faithfulness loss.")
    parser.add_argument("--arch-mode", type=str, required=True, choices=["time_only", "static_spatial", "hypothesis_spatial", "hyp_time_spatial", "full_entropy_spatial"])
    parser.add_argument("--data-root", type=Path, default=Path("data/fs_coco"))
    parser.add_argument("--train-manifest", type=Path, default=Path("artifacts/manifests/fscoco_train.jsonl"))
    parser.add_argument("--dev-manifest", type=Path, default=Path("artifacts/manifests/fscoco_dev.jsonl"))
    parser.add_argument("--belief-ckpt", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/checkpoints/belief_v2/clip_l14_scene_belief_v2.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/checkpoints/gates"))
    parser.add_argument("--base-model-id", type=str, default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--controlnet-id", type=str, default="lllyasviel/control_v11p_sd15_scribble")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--alpha-struct", type=float, default=0.35)
    parser.add_argument("--alpha-sem", type=float, default=0.15)
    parser.add_argument("--alpha-reg", type=float, default=0.05)
    parser.add_argument("--target-mean", type=float, default=0.65)
    parser.add_argument("--tol-px", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--compute-log", type=Path, default=Path("docs/compute_log.csv"))
    parser.add_argument("--no-compute-log", action="store_true")
    args = parser.parse_args()

    set_deterministic_mode(args.seed, device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    start_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    # 1. Load frozen SD1.5 + ControlNet Scribble
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    vae = AutoencoderKL.from_pretrained(args.base_model_id, subfolder="vae", torch_dtype=dtype, local_files_only=True).to(device).eval()
    unet = UNet2DConditionModel.from_pretrained(args.base_model_id, subfolder="unet", torch_dtype=dtype, local_files_only=True).to(device).eval()
    controlnet = ControlNetModel.from_pretrained(args.controlnet_id, torch_dtype=dtype, local_files_only=True).to(device).eval()
    text_encoder = CLIPTextModel.from_pretrained(args.base_model_id, subfolder="text_encoder", torch_dtype=dtype, local_files_only=True).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(args.base_model_id, subfolder="tokenizer", local_files_only=True)
    noise_scheduler = DDPMScheduler.from_pretrained(args.base_model_id, subfolder="scheduler", local_files_only=True)

    for m in (vae, unet, controlnet, text_encoder):
        for p in m.parameters():
            p.requires_grad_(False)

    # 2. Load frozen train-only fine-tuned CLIP-L/14@336 for differentiable L_sem(x0_hat, S_k)
    bckpt = torch.load(args.belief_ckpt, map_location="cpu", weights_only=True)
    clip_sem = CLIPModel.from_pretrained(str(bckpt["model_id"]), local_files_only=True).to(device).eval()
    clip_sem.load_state_dict({**clip_sem.state_dict(), **{k: v.to(device) for k, v in bckpt["vision_state_dict"].items()}})
    for p in clip_sem.parameters():
        p.requires_grad_(False)
    clip_res = int(bckpt.get("image_size", 336))
    clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    def _clip_img_emb(img_01: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(img_01.float(), size=(clip_res, clip_res), mode="bilinear", align_corners=False)
        x = (x - clip_mean) / clip_std
        with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=dtype):
            feat = clip_sem.get_image_features(pixel_values=x)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
        return F.normalize(feat.float(), p=2, dim=-1)

    # 3. Instantiate trainable gate
    down_ch = (320, 320, 320, 320, 640, 640, 640, 1280, 1280, 1280, 1280, 1280)
    gate = ConditionalMultiScaleGate(
        arch_mode=args.arch_mode,  # type: ignore[arg-type]
        down_channels=down_ch,
        mid_channels=1280,
        text_dim=768,
        hidden_dim=48,
        c_min=0.15,
        c_max=1.0,
    ).to(device)
    n_params = sum(p.numel() for p in gate.parameters())
    print(f"Initialized ConditionalMultiScaleGate(arch_mode={args.arch_mode}) with {n_params:,} trainable params", flush=True)

    train_recs = read_manifest(args.train_manifest)
    dev_recs = read_manifest(args.dev_manifest)[:200]
    tr_ds = FSCOCOGateDataset(train_recs, args.data_root, resolution=512, prefix_aug=True, seed=args.seed)
    dv_ds = FSCOCOGateDataset(dev_recs, args.data_root, resolution=512, prefix_aug=False, seed=args.seed + 1)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    dv_loader = DataLoader(dv_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=1e-4)
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)

    def _step_loss(sk_wob: torch.Tensor, im_m11: torch.Tensor, captions: Tuple[str, ...], ent: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = sk_wob.shape[0]
        with torch.no_grad():
            latents = vae.encode(im_m11.to(dtype=dtype)).latent_dist.sample() * vae.config.scaling_factor
            toks = tokenizer(list(captions), padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").to(device)
            enc_out = text_encoder(toks.input_ids)
            prompt_embeds = enc_out[0]
            pooled_embeds = enc_out[1]
            # Sample timesteps with 50% in low/mid range [50, 450] so x0_hat is sharp for L_struct/L_sem
            t_low = torch.randint(50, 451, (b,), device=device)
            t_high = torch.randint(451, 999, (b,), device=device)
            low_mask = torch.rand(b, device=device) < 0.6
            t = torch.where(low_mask, t_low, t_high)
            noise = torch.randn_like(latents)
            noisy_latents = noise_scheduler.add_noise(latents, noise, t)

            down_res, mid_res = controlnet(
                noisy_latents,
                t,
                encoder_hidden_states=prompt_embeds,
                controlnet_cond=sk_wob.to(dtype=dtype),
                conditioning_scale=1.0,
                return_dict=False,
            )

        mod_down, mod_mid, gstats = gate.modulate(
            sketch_wob=sk_wob,
            down_residuals=down_res,
            mid_residual=mid_res,
            timestep=t,
            text_pooled=pooled_embeds.float(),
            norm_entropy=ent,
            is_cfg_doubled=False,
            base_scale=1.0,
        )

        noise_pred = unet(
            noisy_latents,
            t,
            encoder_hidden_states=prompt_embeds,
            down_block_additional_residuals=mod_down,
            mid_block_additional_residual=mod_mid,
            return_dict=False,
        )[0]

        loss_diff = F.mse_loss(noise_pred.float(), noise.float())

        # Single-step x0_hat reconstruction on low/mid noise steps (t <= 450)
        low_idx = (t <= 450).nonzero(as_tuple=True)[0]
        loss_struct = torch.tensor(0.0, device=device)
        loss_sem = torch.tensor(0.0, device=device)
        if low_idx.numel() > 0:
            ab = alphas_cumprod[t[low_idx]].view(-1, 1, 1, 1)
            x0_lat = (noisy_latents[low_idx].float() - torch.sqrt(1.0 - ab) * noise_pred[low_idx].float()) / torch.sqrt(ab).clamp_min(1e-3)
            # Decode at 256x256 or 512x512 (512x512 on A6000 fits easily with batch<=8)
            x0_img = torch.clamp((vae.decode((x0_lat / vae.config.scaling_factor).to(dtype=dtype), return_dict=False)[0].float() + 1.0) * 0.5, 0.0, 1.0)

            # L_struct: tolerance-aware soft Sobel edge recall on foreground sketch pixels
            e_gen = _sobel_soft_edge(x0_img)
            k_tol = 2 * args.tol_px + 1
            e_gen_tol = F.max_pool2d(e_gen, kernel_size=k_tol, stride=1, padding=args.tol_px)
            sk_fg = (sk_wob[low_idx].mean(dim=1, keepdim=True) >= 0.25).float()
            loss_struct = ((1.0 - e_gen_tol) * sk_fg).sum() / sk_fg.sum().clamp_min(1.0)

            # L_sem: discriminative sketch-image consistency in frozen CLIP-L/14@336 space (black-on-white sketch)
            sk_bow = 1.0 - sk_wob[low_idx]
            with torch.no_grad():
                sk_emb = _clip_img_emb(sk_bow)
            gen_emb = _clip_img_emb(x0_img)
            loss_sem = (1.0 - (gen_emb * sk_emb).sum(dim=-1)).mean()

        # L_reg: boundary regularizer + mean budget anchor
        mean_g = torch.tensor(gstats["mean_gate"], device=device)
        # Recompute differentiable mean gate from a lightweight proxy: use mod_mid/mid_res ratio or direct tensor
        # Note: compute_gate_boundary_regularizer on down_gates is handled via direct budget penalty below
        dg, mg = gate.predict_gates(sk_wob, down_res, mid_res, timestep=t, text_pooled=pooled_embeds.float(), norm_entropy=ent)
        gate_means = torch.stack([g.mean() for g in dg] + [mg.mean()])
        loss_reg = compute_gate_boundary_regularizer(gate_means) + 2.0 * (gate_means.mean() - args.target_mean) ** 2

        total = loss_diff + args.alpha_struct * loss_struct + args.alpha_sem * loss_sem + args.alpha_reg * loss_reg
        metrics = {
            "total": float(total.item()),
            "diff": float(loss_diff.item()),
            "struct": float(loss_struct.item()),
            "sem": float(loss_sem.item()),
            "reg": float(loss_reg.item()),
            "g_mean": float(gate_means.mean().item()),
            "g_std": float(gstats["mean_spatial_std"]),
        }
        return total, metrics

    best_dev = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        gate.train()
        tr_sums: Dict[str, float] = {k: 0.0 for k in ("total", "diff", "struct", "sem", "g_mean", "g_std")}
        n_steps = 0
        for sk_wob, im_m11, caps, ent in tr_loader:
            sk_wob = sk_wob.to(device)
            im_m11 = im_m11.to(device)
            ent = ent.to(device=device, dtype=torch.float32)

            optimizer.zero_grad()
            loss, m = _step_loss(sk_wob, im_m11, tuple(caps), ent)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            optimizer.step()

            for k in tr_sums:
                tr_sums[k] += m[k]
            n_steps += 1
            if n_steps % 200 == 0:
                print(
                    f"  ep {epoch} step {n_steps}/{len(tr_loader)} | loss={tr_sums['total']/n_steps:.4f} "
                    f"(diff={tr_sums['diff']/n_steps:.4f}, struct={tr_sums['struct']/n_steps:.4f}, sem={tr_sums['sem']/n_steps:.4f}) "
                    f"| g_mean={tr_sums['g_mean']/n_steps:.3f} g_std={tr_sums['g_std']/n_steps:.3f}",
                    flush=True,
                )

        gate.eval()
        dv_tot, dv_n = 0.0, 0
        with torch.no_grad():
            for sk_wob, im_m11, caps, ent in dv_loader:
                loss, _ = _step_loss(sk_wob.to(device), im_m11.to(device), tuple(caps), ent.to(device=device, dtype=torch.float32))
                dv_tot += float(loss.item())
                dv_n += 1
        dv_loss = dv_tot / max(dv_n, 1)
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={tr_sums['total']/max(n_steps,1):.4f} | dev_loss={dv_loss:.4f}", flush=True)
        if dv_loss < best_dev:
            best_dev = dv_loss
            best_state = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}

    assert best_state is not None
    ckpt_path = args.out_dir / f"gate_{args.arch_mode}_sd15.pt"
    torch.save(
        {
            "arch_mode": args.arch_mode,
            "down_channels": down_ch,
            "mid_channels": 1280,
            "text_dim": 768,
            "hidden_dim": 48,
            "c_min": 0.15,
            "c_max": 1.0,
            "state_dict": best_state,
            "best_dev_loss": round(best_dev, 5),
            "seed": args.seed,
        },
        ckpt_path,
    )

    elapsed_s = time.monotonic() - t0
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if device.startswith("cuda") else 0.0
    if not args.no_compute_log:
        end_utc = datetime.now(timezone.utc).isoformat()
        wall_h = elapsed_s / 3600.0
        append_compute_log(
            log_path=args.compute_log,
            run_id=f"train_gate_{args.arch_mode}",
            start_utc=start_utc,
            end_utc=end_utc,
            device_type=torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU",
            device_count=1 if device.startswith("cuda") else 0,
            wall_hours=wall_h,
            gpu_hours=wall_h if device.startswith("cuda") else 0.0,
            rate_usd_per_gpu_hour=0.59 if device.startswith("cuda") else 0.0,
            notes=f"arch={args.arch_mode}, epochs={args.epochs}, dev_loss={best_dev:.4f}, peak_vram_mb={peak_vram}",
        )
    print(f"Saved {ckpt_path} (best_dev_loss={best_dev:.5f}, elapsed={elapsed_s:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
