#!/usr/bin/env python3
"""End-to-end CUDA/CPU smoke diagnostics: seed replay, scale-zero, conditioning, and hook equivalence."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import numpy as np
import torch
import yaml

from sketchbelief.beliefs import SpatialConfidenceMap
from sketchbelief.data import (
    extract_stroke_prefix,
    generate_synthetic_fixture_dataset,
    load_stroke_data,
    preprocess_sketch,
    read_manifest,
)
from sketchbelief.models import (
    ControlNetGuidanceHook,
    GuidanceSchedule,
    PyTorchCudaDiagnosticGenerator,
)


def main() -> int:
    syn_dir = Path("artifacts/synthetic_fixtures")
    if not (syn_dir / "manifests" / "smoke_synthetic.jsonl").exists():
        generate_synthetic_fixture_dataset(syn_dir, n_samples=16, seed=42)

    records = read_manifest(syn_dir / "manifests" / "smoke_synthetic.jsonl")
    assert len(records) >= 2, "Expected at least 2 smoke records"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gen = PyTorchCudaDiagnosticGenerator(device=device, dtype="float32")
    base_cfg = yaml.safe_load(Path("configs/smoke_synthetic.yaml").read_text(encoding="utf-8"))

    sk_a, ten_a, _ = preprocess_sketch(syn_dir / records[0].sketch_path, resolution=512)
    sk_b, _, _ = preprocess_sketch(syn_dir / records[1].sketch_path, resolution=512)
    prompt = base_cfg["prompt_template"]
    seed = 12345

    # 1. Seed replay determinism
    out_a1 = gen.generate(sk_a, prompt, seed, base_cfg)
    out_a2 = gen.generate(sk_a, prompt, seed, base_cfg)
    diff_replay = float(np.max(np.abs(np.asarray(out_a1.image, dtype=np.int16) - np.asarray(out_a2.image, dtype=np.int16))))
    assert diff_replay == 0.0, f"Seed replay failed: max pixel diff {diff_replay}"

    # 2. Scale-zero diagnostic: two different sketches produce identical outputs when conditioning scale == 0
    zero_cfg = dict(base_cfg)
    zero_cfg["controlnet_conditioning_scale"] = 0.0
    out_z_a = gen.generate(sk_a, prompt, seed, zero_cfg)
    out_z_b = gen.generate(sk_b, prompt, seed, zero_cfg)
    diff_scale_zero = float(np.max(np.abs(np.asarray(out_z_a.image, dtype=np.int16) - np.asarray(out_z_b.image, dtype=np.int16))))
    assert diff_scale_zero == 0.0, f"Scale-zero failed: different sketches differed by {diff_scale_zero}"

    # 3. Different-sketch sensitivity at scale=1.0
    out_b1 = gen.generate(sk_b, prompt, seed, base_cfg)
    diff_sketches = float(np.mean(np.abs(np.asarray(out_a1.image, dtype=np.float32) - np.asarray(out_b1.image, dtype=np.float32))))
    assert diff_sketches > 1.0, f"Conditioning ineffective: mean diff={diff_sketches}"

    # 4. All-ones spatial confidence map + fixed schedule equivalence
    ones_hook = ControlNetGuidanceHook(
        schedule=GuidanceSchedule(schedule_type="fixed", base_scale=1.0),
        confidence_map=SpatialConfidenceMap.all_ones(1, 512, 512, device=device, dtype=torch.float32),
    )
    out_ones = gen.generate(sk_a, prompt, seed, base_cfg, guidance_hook=ones_hook)
    diff_ones = float(np.max(np.abs(np.asarray(out_a1.image, dtype=np.int16) - np.asarray(out_ones.image, dtype=np.int16))))
    assert diff_ones == 0.0, f"All-ones map equivalence failed: max diff={diff_ones}"

    # 5. Spatial distance gating produces distinct controlled output
    dist_hook = ControlNetGuidanceHook(
        schedule=GuidanceSchedule(schedule_type="early_structural", base_scale=1.0, min_scale=0.25),
        confidence_map=SpatialConfidenceMap.from_sketch_distance(ten_a.unsqueeze(0).to(device), sigma_px=24.0, c_min=0.15),
    )
    out_dist = gen.generate(sk_a, prompt, seed, base_cfg, guidance_hook=dist_hook)
    diff_dist = float(np.mean(np.abs(np.asarray(out_a1.image, dtype=np.float32) - np.asarray(out_dist.image, dtype=np.float32))))
    assert diff_dist > 0.5, f"Spatial distance gating produced negligible difference: {diff_dist}"

    # 6. Partial-sketch stroke-prefix check (25%, 50%, 75%, 100%)
    stroke_path = syn_dir / str(records[0].stroke_path)
    stroke_data = load_stroke_data(stroke_path)
    prefix_counts = []
    for frac in (0.25, 0.50, 0.75, 1.00):
        pref = extract_stroke_prefix(stroke_data, prefix_fraction=frac)
        prefix_counts.append(int(pref["kept_strokes"]))
        cmap_pref = SpatialConfidenceMap.from_stroke_prefix(stroke_data, prefix_fraction=frac, target_resolution=256, device=device)
        assert float(cmap_pref.tensor.min().item()) >= 0.0
        assert float(cmap_pref.tensor.max().item()) <= 1.0
    assert prefix_counts == sorted(prefix_counts), f"Non-monotonic prefix counts: {prefix_counts}"

    diag_report = {
        "status": "passed",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "seed_replay_max_diff": diff_replay,
        "scale_zero_cross_sketch_max_diff": diff_scale_zero,
        "scale_one_cross_sketch_mean_diff": round(diff_sketches, 4),
        "all_ones_baseline_equiv_max_diff": diff_ones,
        "spatial_gating_vs_baseline_mean_diff": round(diff_dist, 4),
        "prefix_trajectory_verified": True,
        "prefix_kept_strokes_25_50_75_100": prefix_counts,
    }
    report_path = Path("artifacts/smoke_diagnostics_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(diag_report, indent=2), encoding="utf-8")
    print(json.dumps(diag_report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
