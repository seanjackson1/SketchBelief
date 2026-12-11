"""Deterministic seed derivation, environment capture, and CUDA reproducibility."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import random
import subprocess
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def derive_sample_seed(global_seed: int, sample_id: str, seed_idx: int = 0) -> int:
    """Derive an order-independent deterministic 31-bit seed from (global_seed, sample_id, seed_idx)."""
    payload = f"{global_seed}:{sample_id}:{seed_idx}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="big") % (2**31 - 1)


def set_deterministic_mode(seed: int, device: str = "cpu") -> None:
    """Configure Python, NumPy, and PyTorch deterministic RNG state."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_state(repo_dir: str | Path = ".") -> Dict[str, Any]:
    """Capture current Git commit, branch, and dirty state without failing outside Git."""
    cwd = str(repo_dir)
    def _run(args: list[str]) -> str:
        try:
            res = subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return res.stdout.strip() if res.returncode == 0 else ""
        except Exception:  # noqa: BLE001
            return ""

    commit = _run(["rev-parse", "HEAD"])
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    dirty_status = _run(["status", "--short"])
    return {
        "commit": commit or "unknown",
        "branch": branch or "unknown",
        "is_dirty": bool(dirty_status),
        "dirty_files_count": len(dirty_status.splitlines()) if dirty_status else 0,
    }


def get_hardware_info(device: str = "cuda:0") -> Dict[str, Any]:
    """Capture CPU, GPU, CUDA, and VRAM details."""
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "requested_device": device,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if torch.cuda.is_available():
        dev_idx = 0
        if ":" in str(device):
            try:
                dev_idx = int(str(device).split(":")[1])
            except ValueError:
                dev_idx = 0
        if dev_idx < torch.cuda.device_count():
            props = torch.cuda.get_device_properties(dev_idx)
            info["gpu_name"] = props.name
            info["gpu_total_vram_mb"] = round(props.total_memory / (1024.0 * 1024.0), 2)
    return info


def get_package_versions() -> Dict[str, str]:
    """Capture exact installed versions of key ML/reproducibility packages."""
    pkgs = [
        "torch",
        "torchvision",
        "transformers",
        "diffusers",
        "accelerate",
        "huggingface-hub",
        "safetensors",
        "numpy",
        "pillow",
        "matplotlib",
        "pyyaml",
        "pydantic",
        "pytest",
    ]
    versions: Dict[str, str] = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "not_installed"
    return versions
