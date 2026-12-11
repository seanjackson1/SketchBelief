#!/usr/bin/env python3
"""Dev-set hyperparameter sweep for ControlNet conditioning scale and CFG scale.

Runs A (B0) on a deterministic subset of FS-COCO dev (never eval) across a grid
of (controlnet_conditioning_scale, guidance_scale), evaluates each run, and
writes a ranked summary table + JSON for Pareto selection.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

from sketchbelief.data import read_manifest, write_manifest


def _parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _metric_mean(agg: Dict[str, Any], key: str) -> float | None:
    m = agg.get("metrics", {}).get(key, {})
    if "mean" in m and m["mean"] is not None:
        return float(m["mean"])
    if "value" in m and m["value"] is not None:
        return float(m["value"])
    return None


def _fmt(val: float | None, digits: int = 4) -> str:
    return "N/A" if val is None else f"{val:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run dev-set sweep for ControlNet baseline.")
    parser.add_argument("--base-config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--dev-manifest", type=Path, default=Path("artifacts/manifests/fscoco_dev.jsonl"))
    parser.add_argument("--num-sketches", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/sweeps/dev_b0_grid"))
    parser.add_argument("--cond-scales", type=str, default="0.4,0.6,0.8,1.0")
    parser.add_argument("--cfg-scales", type=str, default="5.0,7.5")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-compute-log", action="store_true")
    args = parser.parse_args()

    if not args.dev_manifest.exists():
        print(f"ERROR: dev manifest not found: {args.dev_manifest}", file=sys.stderr)
        return 1

    base_cfg = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_dev = read_manifest(args.dev_manifest)
    subset = all_dev[: args.num_sketches]
    if not subset:
        print("ERROR: dev manifest is empty", file=sys.stderr)
        return 1

    subset_manifest = args.output_dir / f"dev_subset_{len(subset)}.jsonl"
    write_manifest(subset, subset_manifest)
    print(f"Staged dev subset: {subset_manifest} ({len(subset)} sketches)")

    cond_scales = _parse_float_list(args.cond_scales)
    cfg_scales = _parse_float_list(args.cfg_scales)

    rows: List[Dict[str, Any]] = []
    py = sys.executable

    for cond in cond_scales:
        for cfg_s in cfg_scales:
            tag = f"cond_{cond:g}_cfg_{cfg_s:g}"
            run_dir = args.output_dir / "runs" / tag
            cfg_path = args.output_dir / f"{tag}.yaml"
            eval_json = run_dir / "eval" / "aggregate_metrics.json"

            run_cfg = dict(base_cfg)
            run_cfg["run_id"] = f"dev_sweep_{tag}"
            run_cfg["manifest_path"] = str(subset_manifest)
            run_cfg["output_dir"] = str(run_dir)
            run_cfg["expected_cohort_size"] = len(subset)
            run_cfg["global_seed"] = args.seed
            run_cfg["seeds_per_sketch"] = 1
            run_cfg["controlnet_conditioning_scale"] = float(cond)
            run_cfg["guidance_scale"] = float(cfg_s)
            if isinstance(run_cfg.get("guidance"), dict):
                run_cfg["guidance"] = dict(run_cfg["guidance"])
                run_cfg["guidance"]["base_scale"] = float(cond)

            cfg_path.write_text(yaml.safe_dump(run_cfg, sort_keys=False), encoding="utf-8")

            if not eval_json.exists():
                gen_cmd = [py, "scripts/generate.py", "--config", str(cfg_path)]
                if args.no_compute_log:
                    gen_cmd.append("--no-compute-log")
                print(f"\n=== Running {tag} ===")
                res = subprocess.run(gen_cmd, check=False)
                if res.returncode != 0:
                    print(f"ERROR: generate.py failed for {tag} (exit {res.returncode})", file=sys.stderr)
                    return res.returncode

                eval_cmd = [py, "scripts/evaluate.py", "--run-dir", str(run_dir)]
                res = subprocess.run(eval_cmd, check=False)
                if res.returncode != 0:
                    print(f"ERROR: evaluate.py failed for {tag} (exit {res.returncode})", file=sys.stderr)
                    return res.returncode
            else:
                print(f"=== Skipping {tag} (already evaluated) ===")

            agg = json.loads(eval_json.read_text(encoding="utf-8"))
            rows.append(
                {
                    "tag": tag,
                    "cond_scale": cond,
                    "cfg_scale": cfg_s,
                    "edge_f1": _metric_mean(agg, "structural_edge_f1"),
                    "chamfer_l1": _metric_mean(agg, "structural_chamfer_l1"),
                    "retrieval_sim": _metric_mean(agg, "sketch_image_retrieval_similarity"),
                    "clip_sim": _metric_mean(agg, "clip_similarity"),
                    "lpips": _metric_mean(agg, "lpips_distance"),
                    "dinov2_dist": _metric_mean(agg, "dinov2_perceptual_distance"),
                    "kid": _metric_mean(agg, "kid"),
                }
            )

    summary_json = args.output_dir / "summary.json"
    summary_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    lines = [
        f"# Dev Sweep Summary ({len(subset)} FS-COCO dev sketches, seed={args.seed})",
        "",
        "| cond_scale | cfg_scale | Edge F1 (↑) | Chamfer (↓) | Retr Sim (↑) | CLIP (↑) | LPIPS (↓) | DINOv2 Dist (↓) | KID (↓) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['cond_scale']:g} | {r['cfg_scale']:g} | "
            f"{_fmt(r['edge_f1'])} | {_fmt(r['chamfer_l1'], 2)} | {_fmt(r['retrieval_sim'])} | "
            f"{_fmt(r['clip_sim'])} | {_fmt(r['lpips'])} | {_fmt(r['dinov2_dist'])} | {_fmt(r['kid'], 5)} |"
        )
    md = "\n".join(lines) + "\n"
    (args.output_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
