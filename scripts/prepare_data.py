#!/usr/bin/env python3
"""Prepare FS-COCO/SEVA dataset manifests or synthetic verification fixtures."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import yaml
from PIL import Image, ImageDraw

from sketchbelief.data import (
    DatasetNotFoundError,
    ManifestRecord,
    compute_manifest_hashes,
    create_grouped_splits,
    generate_synthetic_fixture_dataset,
    load_fscoco_records,
    load_seva_records,
    preprocess_reference_image,
    preprocess_sketch,
    sample_cohort,
    write_manifest,
)


def _build_triplet_preview(
    records: List[ManifestRecord],
    root_dir: Path,
    out_path: Path,
    resolution: int = 256,
    max_items: int = 4,
) -> Path:
    """Create a visual preview grid of raw sketch, preprocessed sketch, and reference image."""
    chosen = records[:max_items]
    cols = 3
    rows = len(chosen)
    margin = 16
    header_h = 34
    cell = resolution
    canvas_w = cols * cell + (cols + 1) * margin
    canvas_h = rows * cell + (rows + 1) * margin + header_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(248, 248, 248))
    draw = ImageDraw.Draw(canvas)

    headers = ["Raw Sketch", "Preprocessed (ControlNet Input)", "Reference Photo (Eval Only)"]
    for c_idx, title in enumerate(headers):
        draw.text((margin + c_idx * (cell + margin), 10), title, fill=(20, 20, 20))

    for r_idx, rec in enumerate(chosen):
        y0 = header_h + margin + r_idx * (cell + margin)
        raw_sk = Image.open(root_dir / rec.sketch_path).convert("RGB").resize((cell, cell))
        prep_sk, _, _ = preprocess_sketch(root_dir / rec.sketch_path, resolution=cell)
        canvas.paste(raw_sk, (margin, y0))
        canvas.paste(prep_sk, (margin + (cell + margin), y0))
        if rec.image_path and (root_dir / rec.image_path).exists():
            ref_im, _, _ = preprocess_reference_image(root_dir / rec.image_path, resolution=cell)
            canvas.paste(ref_im, (margin + 2 * (cell + margin), y0))
        draw.text((margin + 4, y0 + 4), rec.sample_id, fill=(220, 30, 30))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare SketchBelief dataset manifests.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument(
        "--synthetic-fixture",
        action="store_true",
        help="Generate synthetic_fixture data strictly for offline pipeline testing (never target results).",
    )
    parser.add_argument("--n-synthetic", type=int, default=16)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    timestamp = datetime.now(timezone.utc).isoformat()

    if args.synthetic_fixture:
        syn_root = Path("artifacts/synthetic_fixtures")
        all_manifest, records = generate_synthetic_fixture_dataset(
            syn_root, n_samples=args.n_synthetic, seed=int(cfg.get("splits", {}).get("seed", 42))
        )
        preview_path = _build_triplet_preview(
            [r for r in records if r.split == "eval"],
            syn_root,
            syn_root / "previews" / "triplet_preview.png",
        )
        summary = {
            "timestamp_utc": timestamp,
            "mode": "synthetic_fixture",
            "is_target_task": False,
            "status": "ready_for_smoke_tests",
            "all_manifest": str(all_manifest),
            "smoke_manifest": str(syn_root / "manifests" / "smoke_synthetic.jsonl"),
            "eval_manifest": str(syn_root / "manifests" / "eval_synthetic.jsonl"),
            "preview_grid": str(preview_path),
            "total_records": len(records),
            "hashes": {
                "all": compute_manifest_hashes(all_manifest),
                "smoke": compute_manifest_hashes(syn_root / "manifests" / "smoke_synthetic.jsonl"),
            },
        }
        report_path = syn_root / "synthetic_prep_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0

    data_root = Path(cfg["data_root"])
    seva_root = Path(cfg.get("seva_root", "data/seva"))
    manifest_dir = Path(cfg["manifest_dir"])
    report_path = Path(cfg["report_path"])
    report: Dict[str, Any] = {
        "timestamp_utc": timestamp,
        "mode": "target_dataset",
        "is_target_task": True,
        "dataset": cfg.get("dataset", "fs_coco"),
        "data_root": str(data_root),
        "seva_root": str(seva_root),
    }

    try:
        records = load_fscoco_records(data_root)
    except DatasetNotFoundError as exc:
        report["status"] = "blocked_missing_dataset"
        report["error"] = str(exc)
        report["seva_status"] = "missing" if not seva_root.exists() else "present"
        report["remediation"] = (
            "Download FS-COCO (CC BY-NC 4.0; Chowdhury et al., ECCV 2022) into data/fs_coco/ "
            "and SEVA (Mukherjee et al., 2023) into data/seva/, then re-run prepare_data.py."
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    split_cfg = cfg["splits"]
    split_map = create_grouped_splits(
        records,
        train_frac=float(split_cfg["train_frac"]),
        dev_frac=float(split_cfg["dev_frac"]),
        eval_frac=float(split_cfg["eval_frac"]),
        seed=int(split_cfg["seed"]),
    )
    manifest_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}
    hashes: Dict[str, Dict[str, str]] = {}
    for split_name, split_recs in split_map.items():
        mpath = manifest_dir / f"fscoco_{split_name}.jsonl"
        write_manifest(split_recs, mpath)
        written[split_name] = str(mpath)
        hashes[split_name] = compute_manifest_hashes(mpath)

    eval_recs = split_map["eval"]
    cohort_cfg = cfg["cohorts"]
    c_seed = int(cohort_cfg["seed"])
    for cname, n_key in [("smoke", "smoke_n"), ("pilot", "pilot_n"), ("eval_cohort", "eval_n")]:
        n_target = min(int(cohort_cfg[n_key]), len(eval_recs))
        cohort = sample_cohort(
            eval_recs,
            n=n_target,
            seed=c_seed,
            stratify_key=cohort_cfg.get("stratify_key"),
            target_split="smoke" if cname == "smoke" else ("pilot" if cname == "pilot" else "eval"),
        )
        cpath = manifest_dir / f"fscoco_{cname}.jsonl"
        write_manifest(cohort, cpath)
        written[cname] = str(cpath)
        hashes[cname] = compute_manifest_hashes(cpath)

    preview_path = _build_triplet_preview(
        eval_recs,
        data_root,
        manifest_dir / "fscoco_triplet_preview.png",
    )

    seva_status = "missing"
    if seva_root.exists():
        try:
            seva_recs = load_seva_records(seva_root)
            seva_mpath = manifest_dir / "seva_all.jsonl"
            write_manifest(seva_recs, seva_mpath)
            written["seva_all"] = str(seva_mpath)
            hashes["seva_all"] = compute_manifest_hashes(seva_mpath)
            seva_status = f"ready ({len(seva_recs)} records)"
        except DatasetNotFoundError as exc:
            seva_status = f"incomplete: {exc}"

    report["status"] = "completed"
    report["manifests"] = written
    report["hashes"] = hashes
    report["preview_grid"] = str(preview_path)
    report["seva_status"] = seva_status
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
