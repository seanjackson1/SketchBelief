#!/usr/bin/env python3
"""Validate dataset manifests, image/stroke integrity, preprocessing, and split isolation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

from sketchbelief.data import (
    ManifestRecord,
    compute_manifest_hashes,
    preprocess_sketch,
    read_manifest,
    validate_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate SketchBelief dataset manifests.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--manifest", type=Path, default=None, help="Optional single manifest to validate")
    parser.add_argument("--root-dir", type=Path, default=None, help="Root dir for relative asset paths")
    parser.add_argument("--synthetic-fixture", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    prep_cfg = cfg.get("preprocessing", {})

    if args.synthetic_fixture and args.manifest is None:
        args.manifest = Path("artifacts/synthetic_fixtures/manifests/all_synthetic.jsonl")
        args.root_dir = Path("artifacts/synthetic_fixtures")

    manifests_to_check: List[Path] = []
    if args.manifest is not None:
        manifests_to_check.append(args.manifest)
        root_dir = args.root_dir or Path(cfg.get("data_root", "."))
        out_path = (
            Path("artifacts/synthetic_fixtures/synthetic_validation_report.json")
            if args.synthetic_fixture
            else Path(cfg.get("validation_report_path", "artifacts/data_validation_report.json"))
        )
    else:
        manifest_dir = Path(cfg["manifest_dir"])
        root_dir = args.root_dir or Path(cfg["data_root"])
        out_path = Path(cfg.get("validation_report_path", "artifacts/data_validation_report.json"))
        if manifest_dir.exists():
            manifests_to_check = sorted(manifest_dir.glob("*.jsonl"))

    if not manifests_to_check:
        report = {
            "status": "blocked_no_manifests",
            "manifest_dir": str(cfg.get("manifest_dir")),
            "error": "No manifests found to validate. Run prepare_data.py with target dataset first.",
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    seva_root = Path(cfg.get("seva_root", "data/seva"))
    all_records: List[ManifestRecord] = []
    per_manifest: Dict[str, Any] = {}
    any_invalid = False
    for mpath in manifests_to_check:
        recs = read_manifest(mpath)
        all_records.extend(recs)
        rep = validate_manifest(recs, root_dir=root_dir, check_files_exist=True)
        is_seva = mpath.name.startswith("seva_")
        m_root = seva_root if is_seva else root_dir
        rep = validate_manifest(
            recs,
            root_dir=m_root,
            check_files_exist=True,
            require_images=not is_seva,
        )
        if not rep.is_valid:
            any_invalid = True
        per_manifest[str(mpath)] = {
            "hashes": compute_manifest_hashes(mpath),
            "report": rep.model_dump(),
        }

    # Explicit cross-split leakage check on primary FS-COCO splits (train/dev/eval)
    if args.manifest is None:
        m_dir = Path(cfg["manifest_dir"])
        primary_paths = [m_dir / "fscoco_train.jsonl", m_dir / "fscoco_dev.jsonl", m_dir / "fscoco_eval.jsonl"]
        if all(p.exists() for p in primary_paths):
            combined_primary = []
            for p in primary_paths:
                combined_primary.extend(read_manifest(p))
            rep_comb = validate_manifest(combined_primary, root_dir=root_dir, check_files_exist=False)
            if not rep_comb.is_valid:
                any_invalid = True
            per_manifest["fscoco_combined_primary"] = {
                "hashes": {},
                "report": rep_comb.model_dump(),
            }
        for cname in ["smoke", "pilot", "eval_cohort"]:
            cpath = m_dir / f"fscoco_{cname}.jsonl"
            train_path = m_dir / "fscoco_train.jsonl"
            if train_path.exists() and cpath.exists():
                combined_cohorts = read_manifest(train_path) + read_manifest(cpath)
                rep_coh = validate_manifest(combined_cohorts, root_dir=root_dir, check_files_exist=False)
                if not rep_coh.is_valid:
                    any_invalid = True
                per_manifest[f"fscoco_train_plus_{cname}"] = {
                    "hashes": {},
                    "report": rep_coh.model_dump(),
                }

    # Verify preprocessing transform on first valid record
    preprocess_check: Dict[str, Any] = {"checked": False}
    if all_records:
        first = all_records[0]
        sk_abs = (root_dir / first.sketch_path) if not Path(first.sketch_path).is_absolute() else Path(first.sketch_path)
        if sk_abs.exists():
            out_img, tensor, xform = preprocess_sketch(
                sk_abs,
                resolution=int(prep_cfg.get("resolution", 512)),
                line_polarity=prep_cfg.get("line_polarity", "white_on_black"),
                pad_mode=prep_cfg.get("pad_mode", "letterbox"),
                binarize_threshold=prep_cfg.get("binarize_threshold"),
                source_polarity=prep_cfg.get("source_polarity", "auto"),
            )
            preprocess_check = {
                "checked": True,
                "sample_id": first.sample_id,
                "output_size": list(out_img.size),
                "tensor_shape": list(tensor.shape),
                "tensor_min": float(tensor.min().item()),
                "tensor_max": float(tensor.max().item()),
                "transform": xform.__dict__,
            }

    final_report = {
        "status": "passed" if not any_invalid else "failed",
        "root_dir": str(root_dir),
        "manifests_checked": list(per_manifest.keys()),
        "per_manifest": per_manifest,
        "preprocessing_spot_check": preprocess_check,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(json.dumps(final_report, indent=2))
    return 0 if not any_invalid else 1


if __name__ == "__main__":
    sys.exit(main())
