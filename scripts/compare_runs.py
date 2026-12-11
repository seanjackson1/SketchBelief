#!/usr/bin/env python3
"""Paired sketch-clustered statistical comparison across SketchBelief runs.

Computes paired differences (variant - baseline), 95% sketch-clustered bootstrap CIs,
and two-sided paired sign-flip p-values for per-sample metrics alongside distribution metrics
(standard Inception-v3 FID/KID and unnormalized FD_DINOv2/KD_DINOv2).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from sketchbelief.evaluation import paired_comparison

DEFAULT_PER_SAMPLE_METRICS = [
    "structural_edge_f1",
    "structural_edge_recall_tol",
    "structural_chamfer_l1",
    "sketch_image_retrieval_similarity",
    "clip_sketch_image_similarity",
    "clip_similarity",
    "clip_photorealism",
    "dinov2_perceptual_distance",
    "lpips_distance",
    "within_sketch_diversity",
]

DIST_METRICS = ["fid", "kid", "fd_dinov2", "kd_dinov2"]


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_agg(run_dir: Path) -> Dict[str, Any]:
    return json.loads((run_dir / "eval" / "aggregate_metrics.json").read_text(encoding="utf-8"))


def _fmt_val(v: Optional[float], dec: int = 3) -> str:
    return "N/A" if v is None else f"{float(v):.{dec}f}"


def _fmt_delta(comp: Dict[str, Any], dec: int = 4) -> str:
    if comp.get("status") != "ok" or comp.get("mean_diff") is None:
        return "N/A"
    d = float(comp["mean_diff"])
    lo = comp.get("ci95_low")
    hi = comp.get("ci95_high")
    p = comp.get("sign_flip_p_value")
    sig = "*" if (lo is not None and hi is not None and (lo > 0.0 or hi < 0.0)) else ""
    ci_str = f"[{lo:+.{dec}f}, {hi:+.{dec}f}]" if (lo is not None and hi is not None) else ""
    p_str = f"p={p:.3g}" if p is not None else ""
    return f"{d:+.{dec}f}{sig} {ci_str} ({p_str})".strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired statistical comparison of SketchBelief runs.")
    parser.add_argument("--baseline", type=Path, required=True, help="Reference baseline run directory")
    parser.add_argument("--variants", type=Path, nargs="+", required=True, help="One or more variant run directories")
    parser.add_argument("--metrics", type=str, nargs="*", default=DEFAULT_PER_SAMPLE_METRICS)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    base_agg = _load_agg(args.baseline)
    base_rows = _load_jsonl(args.baseline / "eval" / "per_sample_metrics.jsonl")
    base_name = base_agg.get("run_id") or args.baseline.name

    report: Dict[str, Any] = {
        "baseline": base_name,
        "baseline_dir": str(args.baseline),
        "baseline_distribution": {k: base_agg.get("metrics", {}).get(k) for k in DIST_METRICS},
        "comparisons": {},
    }

    md_lines = [
        f"# Paired Run Comparison (Reference Baseline: `{base_name}`)",
        "",
        "## Distribution Quality Summary",
        "",
        "| Run | N Scored | Inception FID (↓) | Inception KID (↓) | FD_DINOv2 (↓) | KD_DINOv2 (↓) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    all_runs = [args.baseline] + list(args.variants)
    for rdir in all_runs:
        agg = _load_agg(rdir)
        ms = agg.get("metrics", {})
        rid = agg.get("run_id") or rdir.name
        n_sc = agg.get("counts", {}).get("scored", 0)
        md_lines.append(
            f"| `{rid}` | {n_sc} | {_fmt_val(ms.get('fid', {}).get('value'), 2)} | "
            f"{_fmt_val(ms.get('kid', {}).get('value'), 4)} | "
            f"{_fmt_val(ms.get('fd_dinov2', {}).get('value'), 2)} | "
            f"{_fmt_val(ms.get('kd_dinov2', {}).get('value'), 4)} |"
        )

    md_lines.extend(["", "## Paired Differences vs. Baseline (`variant - baseline`, 95% Sketch-Clustered Bootstrap CI)", ""])

    for vdir in args.variants:
        v_agg = _load_agg(vdir)
        v_rows = _load_jsonl(vdir / "eval" / "per_sample_metrics.jsonl")
        v_name = v_agg.get("run_id") or vdir.name

        comps: Dict[str, Any] = {}
        md_lines.extend([
            f"### `{v_name}` vs. `{base_name}`",
            "",
            "| Metric | Baseline Mean | Variant Mean | Paired Δ [95% CI] (sign-flip p) |",
            "|---|---:|---:|---|",
        ])
        for m in args.metrics:
            comp = paired_comparison(base_rows, v_rows, metric_name=m, n_bootstrap=args.n_bootstrap, seed=args.seed)
            comps[m] = comp
            b_mean = base_agg.get("metrics", {}).get(m, {}).get("mean")
            v_mean = v_agg.get("metrics", {}).get(m, {}).get("mean")
            if comp.get("status") == "ok":
                md_lines.append(f"| `{m}` | {_fmt_val(b_mean, 4)} | {_fmt_val(v_mean, 4)} | {_fmt_delta(comp, 4)} |")
        md_lines.append("")
        report["comparisons"][v_name] = {
            "variant_dir": str(vdir),
            "distribution": {k: v_agg.get("metrics", {}).get(k) for k in DIST_METRICS},
            "paired": comps,
        }

    md_text = "\n".join(md_lines) + "\n"
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
