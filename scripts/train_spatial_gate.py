#!/usr/bin/env python3
"""Train a learned spatial confidence gate G_phi(S_k) from FS-COCO sketch-photo edge alignment.

Zero-leakage guarantee:
- Trains strictly on FS-COCO `train` (7,000 sketch-photo pairs).
- Validates and selects checkpoint strictly on FS-COCO `dev` (1,000 pairs).
- Never reads `eval` or `eval_cohort`.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt
from torch.utils.data import DataLoader, TensorDataset

from sketchbelief.data import ManifestRecord, preprocess_sketch, read_manifest
from sketchbelief.models.spatial_gate import SpatialGateNet
from sketchbelief.utils import append_compute_log, set_deterministic_mode


def _sobel_edge_mask(gray_np: np.ndarray, quantile: float = 0.85) -> np.ndarray:
    """Compute binary Sobel edge mask on a [H, W] float32 image in [0, 1]."""
    gx = np.zeros_like(gray_np)
    gy = np.zeros_like(gray_np)
    gx[:, 1:-1] = gray_np[:, 2:] - gray_np[:, :-2]
    gy[1:-1, :] = gray_np[2:, :] - gray_np[:-2, :]
    mag = np.hypot(gx, gy)
    thresh = float(np.quantile(mag, quantile))
    return mag >= max(thresh, 1e-4)


def _prepare_split_tensors(
    records: List[ManifestRecord],
    data_root: Path,
    resolution: int = 256,
    tau_px: float = 8.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (sketch_gray [N,1,H,W], target_align [N,1,H,W], stroke_mask [N,1,H,W])."""

    def _one(rec: ManifestRecord) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sk_path = Path(rec.sketch_path)
        if not sk_path.is_absolute():
            sk_path = (data_root / sk_path).resolve()
        im_path = Path(rec.image_path)
        if not im_path.is_absolute():
            im_path = (data_root / im_path).resolve()

        _, sk_t, _ = preprocess_sketch(
            sk_path,
            resolution=resolution,
            line_polarity="white_on_black",
            pad_mode="letterbox",
            source_polarity="auto",
        )
        sk_gray = sk_t.mean(dim=0).numpy().astype(np.float32)  # [H, W] in [0, 1]
        stroke_fg = sk_gray >= 0.15
        stroke_mask = binary_dilation(stroke_fg, iterations=1).astype(np.float32)

        with Image.open(im_path) as ref_pil:
            ref_gray = (
                np.asarray(ref_pil.convert("L").resize((resolution, resolution), Image.BILINEAR), dtype=np.float32)
                / 255.0
            )
        photo_edges = _sobel_edge_mask(ref_gray, quantile=0.85)
        dist = distance_transform_edt(~photo_edges).astype(np.float32)
        target = (dist <= float(tau_px)).astype(np.float32)
        return sk_gray[None, ...], target[None, ...], stroke_mask[None, ...]

    sketches: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (s, t, m) in enumerate(pool.map(_one, records), 1):
            sketches.append(s)
            targets.append(t)
            masks.append(m)
            if i % 2000 == 0 or i == len(records):
                print(f"  prepared {i}/{len(records)} pairs", flush=True)

    return (
        torch.from_numpy(np.stack(sketches, axis=0)),
        torch.from_numpy(np.stack(targets, axis=0)),
        torch.from_numpy(np.stack(masks, axis=0)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train SpatialGateNet on FS-COCO train/dev.")
    parser.add_argument("--data-root", type=Path, default=Path("data/fs_coco"))
    parser.add_argument("--train-manifest", type=Path, default=Path("artifacts/manifests/fscoco_train.jsonl"))
    parser.add_argument("--dev-manifest", type=Path, default=Path("artifacts/manifests/fscoco_dev.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/spatial_gate"))
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--tau-px", type=float, default=5.0)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--compute-log", type=Path, default=Path("docs/compute_log.csv"))
    args = parser.parse_args()

    set_deterministic_mode(args.seed, device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    start_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    train_recs = read_manifest(args.train_manifest)
    dev_recs = read_manifest(args.dev_manifest)

    print("Preparing FS-COCO train pairs (7000)...", flush=True)
    x_tr, y_tr, m_tr = _prepare_split_tensors(train_recs, args.data_root, args.resolution, args.tau_px)
    print("Preparing FS-COCO dev pairs (1000)...", flush=True)
    x_dv, y_dv, m_dv = _prepare_split_tensors(dev_recs, args.data_root, args.resolution, args.tau_px)

    pos_rate_tr = float((y_tr * m_tr).sum().item() / max(m_tr.sum().item(), 1.0))
    print(f"Train stroke alignment positive rate (dist <= {args.tau_px}px): {pos_rate_tr:.4f}", flush=True)

    train_loader = DataLoader(TensorDataset(x_tr, y_tr, m_tr), batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(TensorDataset(x_dv, y_dv, m_dv), batch_size=args.batch_size, shuffle=False)

    model = SpatialGateNet(base_ch=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_dev_loss = float("inf")
    best_state = None
    best_dev_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb, mb in train_loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
            class_w = torch.where(yb > 0.5, 1.0 - pos_rate_tr, pos_rate_tr)
            w_mb = mb * class_w
            stroke_loss = (bce * w_mb).sum() / w_mb.sum().clamp_min(1.0)
            # Mild regularizer keeping background logits near 0 (prob 0.5)
            bg = 1.0 - mb
            bg_loss = ((torch.sigmoid(logits) - 0.5) ** 2 * bg).sum() / bg.sum().clamp_min(1.0)
            loss = stroke_loss + 0.05 * bg_loss
            loss.backward()
            optimizer.step()
            tr_loss += float(stroke_loss.item()) * xb.shape[0]
        tr_loss /= len(train_recs)

        model.eval()
        dv_loss = 0.0
        correct = 0.0
        total_m = 0.0
        with torch.no_grad():
            for xb, yb, mb in dev_loader:
                xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
                logits = model(xb)
                bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                dv_loss += float((bce * mb).sum().item())
                pred = (torch.sigmoid(logits) >= 0.5).float()
                correct += float(((pred == yb).float() * mb).sum().item())
                total_m += float(mb.sum().item())
        dv_loss /= max(total_m, 1.0)
        dv_acc = correct / max(total_m, 1.0)

        print(f"Epoch {epoch:02d}/{args.epochs} | train_bce={tr_loss:.4f} | dev_bce={dv_loss:.4f} | dev_stroke_acc={dv_acc:.4f}", flush=True)
        if dv_loss < best_dev_loss:
            best_dev_loss = dv_loss
            best_dev_acc = dv_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    ckpt_path = args.out_dir / "fscoco_spatial_gate_v1.pt"
    torch.save(
        {
            "base_ch": 32,
            "resolution": args.resolution,
            "tau_px": args.tau_px,
            "state_dict": best_state,
            "best_dev_bce": round(best_dev_loss, 4),
            "best_dev_stroke_acc": round(best_dev_acc, 4),
            "train_pos_rate": round(pos_rate_tr, 4),
            "seed": args.seed,
        },
        ckpt_path,
    )

    elapsed_s = time.monotonic() - t0
    end_utc = datetime.now(timezone.utc).isoformat()
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        if device.startswith("cuda")
        else 0.0
    )
    wall_hours = elapsed_s / 3600.0
    gpu_hours = wall_hours if device.startswith("cuda") else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"

    report = {
        "checkpoint_path": str(ckpt_path),
        "best_dev_bce": round(best_dev_loss, 4),
        "best_dev_stroke_acc": round(best_dev_acc, 4),
        "train_pos_rate": round(pos_rate_tr, 4),
        "elapsed_seconds": round(elapsed_s, 2),
        "peak_vram_mb": peak_vram_mb,
    }
    (args.out_dir / "fscoco_spatial_gate_v1_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    append_compute_log(
        log_path=args.compute_log,
        run_id="spatial_gate_fscoco_v1",
        start_utc=start_utc,
        end_utc=end_utc,
        device_type=gpu_name,
        device_count=1 if device.startswith("cuda") else 0,
        wall_hours=wall_hours,
        gpu_hours=gpu_hours,
        rate_usd_per_gpu_hour=0.59 if device.startswith("cuda") else 0.0,
        notes=f"train=7000, dev=1000, epochs={args.epochs}, dev_bce={best_dev_loss:.4f}, dev_acc={best_dev_acc:.4f}, peak_vram_mb={peak_vram_mb}",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
