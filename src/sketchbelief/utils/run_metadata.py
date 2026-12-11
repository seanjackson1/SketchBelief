"""Resumable run directory manager with strict config conflict checking and failure logging."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

import torch
import yaml
from PIL import Image, UnidentifiedImageError

from .reproducibility import get_git_state, get_hardware_info, get_package_versions


class ConfigConflictError(RuntimeError):
    """Raised when resuming into a run directory whose resolved config conflicts."""


class RunManager:
    """Manages immutable run config, resumability, per-sample logs, and run metadata."""

    def __init__(self, run_dir: str | Path, config: Dict[str, Any]) -> None:
        self.run_dir = Path(run_dir)
        self.config = dict(config)
        self.images_dir = self.run_dir / "images"
        self.resolved_config_path = self.run_dir / "resolved_config.yaml"
        self.samples_path = self.run_dir / "samples.jsonl"
        self.errors_path = self.run_dir / "errors.jsonl"
        self.metadata_path = self.run_dir / "run_metadata.json"

        self.start_utc: Optional[str] = None
        self._start_mono: Optional[float] = None
        self.completed_keys: Set[Tuple[str, int]] = set()
        self.attempted_count = 0
        self.generated_count = 0
        self.skipped_resumed_count = 0
        self.failed_count = 0

    def initialize(self, overwrite: bool = False) -> None:
        """Create run directory, verify config consistency, and scan completed artifacts."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)

        normalized_new = yaml.safe_dump(self.config, sort_keys=True)
        if self.resolved_config_path.exists() and not overwrite:
            existing_cfg = yaml.safe_load(self.resolved_config_path.read_text(encoding="utf-8"))
            normalized_old = yaml.safe_dump(existing_cfg, sort_keys=True)
            if normalized_old != normalized_new:
                raise ConfigConflictError(
                    f"Run directory '{self.run_dir}' already exists with a different resolved_config.yaml. "
                    "Use a new run_id/output_dir or pass --overwrite to replace."
                )

        if overwrite:
            for p in (self.samples_path, self.errors_path, self.metadata_path):
                if p.exists():
                    p.unlink()

        self.resolved_config_path.write_text(normalized_new, encoding="utf-8")
        self._scan_completed()

        device = str(self.config.get("device", "cpu"))
        if device.startswith("cuda") and torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats(device)
            except Exception:  # noqa: BLE001
                pass

        self.start_utc = datetime.now(timezone.utc).isoformat()
        self._start_mono = time.monotonic()

    def _scan_completed(self) -> None:
        self.completed_keys.clear()
        if not self.samples_path.exists():
            return
        for line in self.samples_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") != "completed":
                continue
            out_img = rec.get("output_image_path")
            if not out_img:
                continue
            img_path = Path(out_img)
            if not img_path.is_absolute():
                img_path = self.run_dir / out_img
            if not img_path.exists():
                continue
            try:
                with Image.open(img_path) as img:
                    img.verify()
            except (UnidentifiedImageError, OSError):
                continue
            self.completed_keys.add((str(rec["sample_id"]), int(rec["seed_idx"])))

    def is_completed(self, sample_id: str, seed_idx: int) -> bool:
        return (sample_id, int(seed_idx)) in self.completed_keys

    def record_sample(self, record: Dict[str, Any]) -> None:
        with self.samples_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
        if record.get("status") == "completed":
            self.completed_keys.add((str(record["sample_id"]), int(record["seed_idx"])))

    def record_error(self, error_record: Dict[str, Any]) -> None:
        with self.errors_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(error_record, sort_keys=True) + "\n")

    def finalize(
        self,
        status: str,
        manifest_hashes: Optional[Dict[str, str]] = None,
        model_info: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Write comprehensive run_metadata.json and return the metadata dict."""
        end_utc = datetime.now(timezone.utc).isoformat()
        wall_seconds = (
            max(0.0, time.monotonic() - self._start_mono) if self._start_mono is not None else 0.0
        )
        device = str(self.config.get("device", "cpu"))
        uses_gpu = device.startswith("cuda") and torch.cuda.is_available() and self.generated_count > 0
        peak_vram_mb = 0.0
        if device.startswith("cuda") and torch.cuda.is_available():
            try:
                peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            except Exception:  # noqa: BLE001
                peak_vram_mb = 0.0

        gpu_hours = (wall_seconds / 3600.0) if uses_gpu else 0.0
        metadata: Dict[str, Any] = {
            "run_id": self.config.get("run_id", self.run_dir.name),
            "status": status,
            "is_synthetic_fixture": bool(self.config.get("is_synthetic_fixture", False)),
            "start_utc": self.start_utc,
            "end_utc": end_utc,
            "wall_seconds": round(wall_seconds, 4),
            "wall_hours": round(wall_seconds / 3600.0, 6),
            "gpu_hours": round(gpu_hours, 6),
            "peak_allocated_vram_mb": peak_vram_mb,
            "attempted_count": self.attempted_count,
            "generated_count": self.generated_count,
            "skipped_resumed_count": self.skipped_resumed_count,
            "failed_count": self.failed_count,
            "total_valid_completed": len(self.completed_keys),
            "global_seed": self.config.get("global_seed"),
            "manifest_path": self.config.get("manifest_path"),
            "manifest_hashes": manifest_hashes or {},
            "model_info": model_info or {},
            "hardware": get_hardware_info(device),
            "git": get_git_state(),
            "packages": get_package_versions(),
        }
        if extra:
            metadata.update(extra)
        self.metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
        return metadata
