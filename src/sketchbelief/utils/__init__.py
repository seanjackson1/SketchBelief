"""Reproducibility, run metadata, and compute tracking utilities."""

from __future__ import annotations

from .compute_tracker import append_compute_log, load_compute_log
from .reproducibility import (
    derive_sample_seed,
    get_git_state,
    get_hardware_info,
    get_package_versions,
    set_deterministic_mode,
)
from .run_metadata import ConfigConflictError, RunManager

__all__ = [
    "ConfigConflictError",
    "RunManager",
    "append_compute_log",
    "derive_sample_seed",
    "get_git_state",
    "get_hardware_info",
    "get_package_versions",
    "load_compute_log",
    "set_deterministic_mode",
]
