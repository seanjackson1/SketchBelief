"""Offline end-to-end integration test on synthetic fixture cohort."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml


def test_end_to_end_synthetic_pipeline_no_dinov2(tmp_path: Path) -> None:
    # Run prepare -> validate -> generate -> evaluate (--skip-dinov2) cleanly on tmp_path
    from sketchbelief.data import generate_synthetic_fixture_dataset, read_manifest, validate_manifest

    syn_dir = tmp_path / "syn"
    all_manifest, records = generate_synthetic_fixture_dataset(syn_dir, n_samples=4, seed=42)
    assert validate_manifest(read_manifest(all_manifest), root_dir=syn_dir).is_valid

    run_dir = tmp_path / "run_smoke"
    cfg = {
        "run_id": "itest_smoke",
        "is_synthetic_fixture": True,
        "backend": "diagnostic_synthetic",
        "dataset": "synthetic_fixture",
        "data_root": str(syn_dir),
        "manifest_path": str(syn_dir / "manifests" / "smoke_synthetic.jsonl"),
        "output_dir": str(run_dir),
        "device": "cpu",
        "dtype": "float32",
        "resolution": 128,
        "global_seed": 42,
        "seeds_per_sketch": 2,
        "num_inference_steps": 4,
        "guidance_scale": 7.5,
        "controlnet_conditioning_scale": 1.0,
        "prompt_regime": "generic_template",
        "prompt_template": "a sketch scene",
        "preprocessing": {"resolution": 128, "line_polarity": "white_on_black", "pad_mode": "letterbox"},
        "guidance": {"variant": "B0", "schedule_type": "fixed", "spatial_gating": False, "confidence_mode": "all_ones"},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    gen_cmd = [sys.executable, "scripts/generate.py", "--config", str(cfg_path), "--no-compute-log"]
    res_gen = subprocess.run(gen_cmd, check=False, capture_output=True, text=True)
    assert res_gen.returncode == 0, res_gen.stderr

    eval_cmd = [sys.executable, "scripts/evaluate.py", "--run-dir", str(run_dir), "--skip-dinov2", "--no-compute-log"]
    res_eval = subprocess.run(eval_cmd, check=False, capture_output=True, text=True)
    assert res_eval.returncode == 0, res_eval.stderr

    agg = json.loads((run_dir / "eval" / "aggregate_metrics.json").read_text(encoding="utf-8"))
    assert agg["counts"]["attempted"] == 4
    assert agg["counts"]["generated"] == 4
    assert agg["counts"]["scored"] == 4
    assert agg["metrics"]["structural_edge_f1"]["status"] == "ok"
    assert agg["metrics"]["fid"]["status"] in {"not_applicable", "not_applicable_small_n"}
    assert agg["metrics"]["fid"]["value"] is None
