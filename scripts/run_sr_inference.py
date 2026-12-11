#!/usr/bin/env python3
"""Sharded SketchingReality SD2.1 inference over the 475 official fscoco-seg/test sketches.
with Bug 1 (use fscoco-seg/test directly), Bug 2 (CLIP Surgery dummy forward + strict=True),
and Bug 3 (val-selected damping + z0-clamped DDIM) fixed.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import torch
from PIL import Image

SR_ROOT = Path("/data/user_storage/ishaan/sketchbelief/external/SketchingReality")
sys.path.insert(0, str(SR_ROOT))


def _worker(gpu_id: int, jobs: list[tuple[int, str, Path, str]], out_dir: Path, damp: float, clamp_z0: float) -> None:
    from scripts.inference import SketchingRealityInference

    dev = torch.device(f"cuda:{gpu_id}")
    ckpt_path = SR_ROOT / "outputs/training_sd21_paper/checkpoint_latest.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    inf = SketchingRealityInference(
        checkpoint_path=str(ckpt_path),
        sketch_encoder_path=str(SR_ROOT / "Scene-Sketch-Segmentation/sketch_seg_best_miou.pth"),
        sd_model_id="sd2-community/stable-diffusion-2-1-base",
        device=dev,
        mixed_precision="fp16",
        num_inference_steps=50,
        guidance_scale=7.5,
    )
    # Fix Bug 2: trigger CLIP Surgery lazy attention module replacement before strict load
    with torch.no_grad():
        _ = inf.sketch_encoder(torch.zeros(1, 3, 224, 224, device=dev), prompt="a person")
    inf.sketch_encoder.load_state_dict(ckpt["sketch_encoder_state_dict"], strict=True)
    inf.sketch_encoder.eval()

    t0 = time.monotonic()
    for done_i, (global_idx, sid, sk_path, cap) in enumerate(jobs, start=1):
        dest = out_dir / f"{sid}.png"
        if dest.exists():
            continue
        sk = Image.open(sk_path).convert("RGB")
        with torch.no_grad():
            g = torch.Generator(device=dev).manual_seed(42 + global_idx)
            st = inf.sketch_transform(sk).unsqueeze(0).to(dev, dtype=torch.float32)
            sf = inf.sketch_encoder(st, prompt=cap)
            te = torch.cat([inf._encode_text([""]), inf._encode_text([cap])])
            lat = (
                torch.randn(1, 4, 64, 64, device=dev, dtype=inf.weight_dtype, generator=g)
                * inf.scheduler.init_noise_sigma
            )
            inf.scheduler.set_timesteps(50)
            for t in inf.scheduler.timesteps:
                l_in = inf.scheduler.scale_model_input(torch.cat([lat, lat]), t)
                np_u, np_c = inf.unet(sample=l_in, timestep=t, encoder_hidden_states=te).sample.chunk(2)
                np_cfg = np_u + 7.5 * (np_c - np_u)
                if damp > 0.0 and int(t) >= 900:
                    sc, sh = inf.modulation_net(
                        sf.float(),
                        np_cfg.float(),
                        lat.float(),
                        torch.tensor([int(t)], device=dev),
                    )
                    np_mod = np_cfg.float() * (1.0 + damp * sc) + damp * sh
                    if clamp_z0 > 0.0:
                        ac = inf.scheduler.alphas_cumprod.to(dev)[int(t)].float()
                        sa = (ac ** 0.5).clamp(min=0.01)
                        s1a = (1.0 - ac) ** 0.5
                        z0 = ((lat.float() - s1a * np_mod) / sa).clamp(-clamp_z0, clamp_z0)
                        np_mod = (lat.float() - sa * z0) / s1a
                    np_cfg = np_mod.to(inf.weight_dtype)
                lat = inf.scheduler.step(np_cfg, t, lat, generator=g).prev_sample
            img = (inf.vae.decode(lat.float() / inf.vae.config.scaling_factor).sample / 2.0 + 0.5).clamp(0.0, 1.0)
            arr = (img.cpu().permute(0, 2, 3, 1).numpy()[0] * 255.0).astype("uint8")
            Image.fromarray(arr).save(dest)
        if done_i % 25 == 0 or done_i == len(jobs):
            print(f"[GPU {gpu_id}] {done_i}/{len(jobs)} completed ({time.monotonic() - t0:.1f}s)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--damp", type=float, required=True)
    parser.add_argument("--clamp-z0", type=float, default=4.0)
    parser.add_argument("--gpus", type=str, default="2,5,6,7")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--belief-manifest",
        type=Path,
        default=None,
        help="S3 manifest: use MAP scene hypothesis as prompt instead of the ground-truth caption (caption-free)",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sk_files = sorted((SR_ROOT / "fscoco-seg/test/sketches").glob("*.png"))
    belief_caps: dict[str, str] = {}
    if args.belief_manifest is not None:
        # Caption-free regime: MAP scene hypothesis z* = argmax_z b(z | S) from the S3 manifest
        # (strictly sketch-only; ground-truth captions are never read).
        import json

        for line in args.belief_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            hyps = rec.get("metadata", {}).get("predicted_scene_hypotheses", {})
            if hyps:
                top = max(hyps.items(), key=lambda kv: float(kv[1]))[0]
                top = top.replace("a realistic photograph of ", "").replace(", natural lighting", "").strip()
                belief_caps[str(rec["sample_id"])] = top
    all_jobs: list[tuple[int, str, Path, str]] = []
    for idx, sk_p in enumerate(sk_files):
        sid = sk_p.stem
        if args.belief_manifest is not None:
            cap = belief_caps[sid]
        else:
            cap = (SR_ROOT / f"fscoco-seg/test/captions/{sid}.txt").read_text().strip()
        all_jobs.append((idx, sid, sk_p, cap))

    gpu_ids = [int(x) for x in args.gpus.split(",")]
    ctx = mp.get_context("spawn")
    procs = []
    for shard_i, gid in enumerate(gpu_ids):
        shard_jobs = all_jobs[shard_i :: len(gpu_ids)]
        p = ctx.Process(target=_worker, args=(gid, shard_jobs, args.out_dir, args.damp, args.clamp_z0))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            return p.exitcode or 1
    print(f"All {len(all_jobs)} samples saved to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
