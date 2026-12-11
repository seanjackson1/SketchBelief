"""Compute accounting CSV logger adhering to project reporting requirements."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List


COMPUTE_LOG_COLUMNS = [
    "run_id",
    "start_utc",
    "end_utc",
    "device_type",
    "device_count",
    "wall_hours",
    "gpu_hours",
    "rate_usd_per_gpu_hour",
    "estimated_usd",
    "rate_source",
    "notes",
]

DEFAULT_A6000_RATE_USD = 0.59
DEFAULT_A6000_RATE_SOURCE = "RunPod Secure Cloud RTX A6000 48GB on-demand ($0.59/GPU-hr, checked 2026-11-17; local cluster billed $0.00)"


def append_compute_log(
    log_path: str | Path,
    run_id: str,
    start_utc: str,
    end_utc: str,
    device_type: str,
    device_count: int,
    wall_hours: float,
    gpu_hours: float,
    rate_usd_per_gpu_hour: float = DEFAULT_A6000_RATE_USD,
    rate_source: str = DEFAULT_A6000_RATE_SOURCE,
    notes: str = "",
) -> Path:
    """Append a single measured run entry to docs/compute_log.csv."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    est_usd = round(gpu_hours * rate_usd_per_gpu_hour, 6)
    row = {
        "run_id": run_id,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "device_type": device_type,
        "device_count": int(device_count),
        "wall_hours": f"{wall_hours:.6f}",
        "gpu_hours": f"{gpu_hours:.6f}",
        "rate_usd_per_gpu_hour": f"{rate_usd_per_gpu_hour:.4f}",
        "estimated_usd": f"{est_usd:.6f}",
        "rate_source": rate_source,
        "notes": notes,
    }
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COMPUTE_LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return path


def load_compute_log(log_path: str | Path) -> List[Dict[str, Any]]:
    """Read compute log rows from CSV."""
    path = Path(log_path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
