"""Offline unit tests for deterministic seeds, resumable runs, and config-conflict refusal."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from sketchbelief.utils import ConfigConflictError, RunManager, derive_sample_seed


def test_derive_sample_seed_order_independence() -> None:
    s1 = derive_sample_seed(42, "sample_alpha", seed_idx=0)
    s2 = derive_sample_seed(42, "sample_alpha", seed_idx=0)
    s3 = derive_sample_seed(42, "sample_beta", seed_idx=0)
    s4 = derive_sample_seed(42, "sample_alpha", seed_idx=1)
    assert s1 == s2
    assert s1 != s3
    assert s1 != s4
    assert 0 <= s1 < 2**31


def test_run_manager_resumability_and_config_conflict(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_01"
    cfg = {"run_id": "run_01", "global_seed": 42, "guidance_scale": 7.5}
    rm = RunManager(run_dir, cfg)
    rm.initialize(overwrite=False)

    img_rel = Path("images/s0__seed0.png")
    Image.new("RGB", (64, 64), (10, 20, 30)).save(run_dir / img_rel)
    rm.record_sample({"sample_id": "s0", "seed_idx": 0, "status": "completed", "output_image_path": str(img_rel)})
    rm.record_error({"sample_id": "s1", "seed_idx": 0, "error": "simulated failure"})
    rm.finalize(status="completed_with_errors")

    # Resuming with identical config skips s0
    rm2 = RunManager(run_dir, cfg)
    rm2.initialize(overwrite=False)
    assert rm2.is_completed("s0", 0) is True
    assert rm2.is_completed("s1", 0) is False

    # Resuming with conflicting config fails cleanly
    bad_cfg = {"run_id": "run_01", "global_seed": 99, "guidance_scale": 7.5}
    rm_conflict = RunManager(run_dir, bad_cfg)
    with pytest.raises(ConfigConflictError, match="different resolved_config.yaml"):
        rm_conflict.initialize(overwrite=False)
