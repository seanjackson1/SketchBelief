#!/usr/bin/env python3
"""Fit the annealed-mixture schedule on the 50-sketch dev slice, then freeze it.

The search is CLIP-T, with Edge F1 required to stay within 0.01 of the map_cold
control on the same slice. guidance_scale and the ControlNet scale are not touched.
The frozen scalars are written back into the SD1.5 and SDXL mixture configs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
T_HOT = (0.05, 0.1, 0.2, 0.4)
WINDOWS = ((0.0, 0.5), (0.2, 0.7), (0.3, 0.8))
CONTROL_MODES = ("map_cold", "shuffle_scores", "uniform", "constant_hot")
FROZEN_CONFIGS = (
    "configs/final/Mix_sd15_s3.yaml",
    "configs/final/Mix_map_cold_sd15.yaml",
    "configs/final/Mix_shuffle_sd15.yaml",
    "configs/final/Mix_uniform_sd15.yaml",
    "configs/final/Mix_constant_hot_sd15.yaml",
    "configs/final/Mix_sdxl_s3.yaml",
)


def _metric(agg: Dict[str, Any], name: str) -> float:
    payload = agg["metrics"][name]
    value = payload.get("sketch_cluster_mean")
    if value is None:
        raise KeyError(f"{name} has no sketch_cluster_mean in {payload}")
    return float(value)


def _run(cmd: List[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def _write_cfg(base: Dict[str, Any], out_path: Path, run_id: str, mode: str, t_hot: float, window: Tuple[float, float]) -> None:
    cfg = json.loads(json.dumps(base))
    cfg["run_id"] = run_id
    cfg["output_dir"] = str(out_path.parent / run_id)
    cfg["guidance"]["belief_sampling_mode"] = mode
    cfg["guidance"]["belief_t_hot"] = float(t_hot)
    cfg["guidance"]["belief_u_hold"] = float(window[0])
    cfg["guidance"]["belief_u_commit"] = float(window[1])
    cfg["guidance"]["variant"] = run_id
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _evaluate(run_dir: Path, device: str) -> Dict[str, float]:
    _run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--run-dir",
            str(run_dir),
            "--device",
            device,
            "--skip-dinov2",
            "--skip-inception",
            "--eval-resolution",
            "512",
        ]
    )
    agg = json.loads((run_dir / "eval" / "aggregate_metrics.json").read_text(encoding="utf-8"))
    return {
        "clip_t": _metric(agg, "clip_similarity"),
        "edge_f1": _metric(agg, "structural_edge_f1"),
    }


def _replace_scalar(text: str, key: str, value: float) -> str:
    import re

    updated, count = re.subn(
        rf"^(\s*{re.escape(key)}:\s*)([^\n]*)$",
        lambda match: f"{match.group(1)}{value}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise RuntimeError(f"Could not rewrite {key}")
    return updated


def _freeze(t_hot: float, window: Tuple[float, float], report_path: Path) -> None:
    for relative in FROZEN_CONFIGS:
        path = ROOT / relative
        text = path.read_text(encoding="utf-8")
        text = _replace_scalar(text, "belief_t_hot", float(t_hot))
        text = _replace_scalar(text, "belief_u_hold", float(window[0]))
        text = _replace_scalar(text, "belief_u_commit", float(window[1]))
        path.write_text(text, encoding="utf-8")
    report_path.write_text(
        json.dumps({"t_hot": t_hot, "u_hold": window[0], "u_commit": window[1]}, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Search and freeze the annealed mixture schedule.")
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs/final/Mix_dev_sd15.yaml")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "artifacts/mixture_sweep")
    parser.add_argument("--edge-tolerance", type=float, default=0.01)
    parser.add_argument("--skip-controls", action="store_true")
    args = parser.parse_args()

    base = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
    python = sys.executable
    rows: List[Dict[str, Any]] = []

    def one(mode: str, t_hot: float, window: Tuple[float, float]) -> Dict[str, float]:
        tag = f"{mode}_th{t_hot:g}_h{window[0]:g}_c{window[1]:g}".replace(".", "p")
        cfg_path = args.work_dir / f"{tag}.yaml"
        _write_cfg(base, cfg_path, tag, mode, t_hot, window)
        _run([python, "scripts/generate.py", "--config", str(cfg_path), "--device", args.device])
        scores = _evaluate(Path(yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["output_dir"]), args.device)
        rows.append({"mode": mode, "t_hot": t_hot, "u_hold": window[0], "u_commit": window[1], **scores})
        return scores

    map_scores = one("map_cold", float(base["guidance"]["belief_t_hot"]), (0.2, 0.7))
    floor = map_scores["edge_f1"] - float(args.edge_tolerance)
    eligible: List[Dict[str, Any]] = []
    for t_hot in T_HOT:
        for window in WINDOWS:
            scores = one("mixture", t_hot, window)
            if scores["edge_f1"] >= floor:
                eligible.append(
                    {
                        "t_hot": t_hot,
                        "u_hold": window[0],
                        "u_commit": window[1],
                        **scores,
                    }
                )
    if not eligible:
        print("No schedule kept Edge F1 within tolerance of map_cold. Frozen config is unchanged.", file=sys.stderr)
        (args.work_dir / "search_results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        return 1
    winner = max(eligible, key=lambda row: (row["clip_t"], row["edge_f1"]))
    _freeze(float(winner["t_hot"]), (float(winner["u_hold"]), float(winner["u_commit"])), args.work_dir / "frozen_schedule.json")
    print(
        f"Froze T_hot={winner['t_hot']} window=({winner['u_hold']}, {winner['u_commit']}) "
        f"CLIP-T={winner['clip_t']:.4f} Edge F1={winner['edge_f1']:.4f}",
        flush=True,
    )
    if not args.skip_controls:
        for mode in CONTROL_MODES:
            if mode == "map_cold":
                continue
            one(mode, float(winner["t_hot"]), (float(winner["u_hold"]), float(winner["u_commit"])))
    (args.work_dir / "search_results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
