"""Versioned JSONL dataset manifests and validation utilities."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import xxhash
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator


ALLOWED_DATASETS = {"fs_coco", "seva", "synthetic_fixture"}
ALLOWED_SPLITS = {"train", "dev", "eval", "smoke", "pilot"}


class ManifestRecord(BaseModel):
    """Canonical manifest entry matching the SketchBelief data contract."""

    sample_id: str
    dataset: str
    split: str
    sketch_path: str
    image_path: Optional[str] = None
    captions: List[str] = Field(default_factory=list)
    stroke_path: Optional[str] = None
    group_id: str
    author_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("sample_id", "group_id", "sketch_path")
    @classmethod
    def _non_empty_string(cls, v: str) -> str:
        if not v or not str(v).strip():
            raise ValueError("Field must be a non-empty string")
        return str(v)

    @field_validator("dataset")
    @classmethod
    def _valid_dataset(cls, v: str) -> str:
        if v not in ALLOWED_DATASETS:
            raise ValueError(f"Unsupported dataset '{v}'. Expected one of {sorted(ALLOWED_DATASETS)}")
        return v

    @field_validator("split")
    @classmethod
    def _valid_split(cls, v: str) -> str:
        if v not in ALLOWED_SPLITS:
            raise ValueError(f"Unsupported split '{v}'. Expected one of {sorted(ALLOWED_SPLITS)}")
        return v


class ManifestValidationReport(BaseModel):
    """Structured report produced by manifest contract validation."""

    is_valid: bool
    total_records: int
    unique_ids: int
    split_counts: Dict[str, int]
    dataset_counts: Dict[str, int]
    missing_files: List[Dict[str, str]]
    corrupt_files: List[Dict[str, str]]
    duplicate_ids: List[str]
    group_leakage_ids: List[Dict[str, Any]]
    author_leakage_ids: List[Dict[str, Any]] = Field(default_factory=list)
    caption_coverage_rate: float
    image_coverage_rate: float
    stroke_coverage_rate: float
    dimension_summary: Dict[str, Any]
    errors: List[str]
    warnings: List[str]


def read_manifest(path: str | Path) -> List[ManifestRecord]:
    """Read a JSONL manifest file into validated ManifestRecord instances."""
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    records: List[ManifestRecord] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line_num, raw in enumerate(f, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {manifest_path}:{line_num}: {exc}") from exc
            records.append(ManifestRecord.model_validate(payload))
    return records


def write_manifest(records: Sequence[ManifestRecord], path: str | Path) -> Path:
    """Write ManifestRecord sequence to JSONL deterministically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.model_dump(), sort_keys=True) + "\n")
    return out_path


def compute_manifest_hashes(path: str | Path) -> Dict[str, str]:
    """Compute SHA-256 and xxhash64 digests of a manifest file."""
    p = Path(path)
    data = p.read_bytes()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "xxhash64": xxhash.xxh64(data).hexdigest(),
    }


def compute_manifest_hash(path: str | Path) -> str:
    """Return canonical SHA-256 hex digest for a manifest file."""
    return compute_manifest_hashes(path)["sha256"]


def resolve_asset_path(asset_path: str, root_dir: Optional[Path]) -> Path:
    """Resolve asset path relative to root_dir when not already absolute."""
    p = Path(asset_path)
    if p.is_absolute() or root_dir is None:
        return p
    return (root_dir / p).resolve()


def _check_image_file(path: Path) -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
    """Verify image integrity and return (width, height) or error string."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            return img.size, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, str(exc)


def _check_stroke_file(path: Path) -> Optional[str]:
    """Verify stroke file can be parsed and preserves ordered strokes."""
    try:
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            strokes = payload.get("strokes") if isinstance(payload, dict) else payload
            if not isinstance(strokes, list) or len(strokes) == 0:
                return "Stroke JSON must contain a non-empty 'strokes' list"
            return None
        if path.suffix.lower() == ".svg":
            text = path.read_text(encoding="utf-8")
            if "<svg" not in text:
                return "Invalid SVG file (missing <svg tag)"
            return None
        if path.suffix.lower() == ".npy":
            import numpy as np

            arr = np.load(path, allow_pickle=False)
            if arr.ndim != 2 or arr.shape[0] == 0:
                return f"Invalid stroke numpy shape: {arr.shape}"
            return None
        return f"Unsupported stroke extension '{path.suffix}'"
    except Exception as exc:  # noqa: BLE001
        return str(exc)


def validate_manifest(
    records: Sequence[ManifestRecord],
    root_dir: str | Path | None = None,
    check_files_exist: bool = True,
    require_images: bool = False,
    require_captions: bool = False,
    max_deep_check_files: int = 15000,
) -> ManifestValidationReport:
    """Validate manifest integrity, file readability, coverage, and split leakage."""
    base_dir = Path(root_dir).resolve() if root_dir is not None else None
    seen_ids: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    group_splits: Dict[str, Set[str]] = defaultdict(set)
    author_splits: Dict[str, Set[str]] = defaultdict(set)

    missing_files: List[Dict[str, str]] = []
    corrupt_files: List[Dict[str, str]] = []
    sketch_dims: List[Tuple[int, int]] = []
    image_dims: List[Tuple[int, int]] = []
    errors: List[str] = []
    warnings: List[str] = []

    caption_present = 0
    image_present = 0
    stroke_present = 0

    total_n = len(records)
    if total_n > max_deep_check_files:
        deep_stride = max(1, total_n // 2000)
        deep_indices: Optional[Set[int]] = set(range(0, total_n, deep_stride)[:2000])
    else:
        deep_indices = None

    for idx, rec in enumerate(records):
        seen_ids[rec.sample_id] += 1
        split_counts[rec.split] += 1
        dataset_counts[rec.dataset] += 1
        group_splits[rec.group_id].add(rec.split)
        if rec.author_id is not None and str(rec.author_id).strip():
            author_splits[str(rec.author_id)].add(rec.split)

        has_captions = any(bool(c.strip()) for c in rec.captions)
        if has_captions:
            caption_present += 1
        elif require_captions:
            errors.append(f"Sample '{rec.sample_id}' has no non-empty captions")

        if rec.image_path is not None:
            image_present += 1
        elif require_images:
            errors.append(f"Sample '{rec.sample_id}' is missing image_path")

        if rec.stroke_path is not None:
            stroke_present += 1

        if check_files_exist:
            run_deep = deep_indices is None or idx in deep_indices

            sk_path = resolve_asset_path(rec.sketch_path, base_dir)
            if not sk_path.exists():
                missing_files.append(
                    {"sample_id": rec.sample_id, "modality": "sketch", "path": str(sk_path)}
                )
            elif sk_path.stat().st_size == 0:
                corrupt_files.append(
                    {"sample_id": rec.sample_id, "modality": "sketch", "path": str(sk_path), "error": "empty file"}
                )
            elif run_deep:
                dims, err = _check_image_file(sk_path)
                if err is not None:
                    corrupt_files.append(
                        {"sample_id": rec.sample_id, "modality": "sketch", "path": str(sk_path), "error": err}
                    )
                elif dims is not None:
                    sketch_dims.append(dims)

            if rec.image_path is not None:
                im_path = resolve_asset_path(rec.image_path, base_dir)
                if not im_path.exists():
                    missing_files.append(
                        {"sample_id": rec.sample_id, "modality": "image", "path": str(im_path)}
                    )
                elif im_path.stat().st_size == 0:
                    corrupt_files.append(
                        {"sample_id": rec.sample_id, "modality": "image", "path": str(im_path), "error": "empty file"}
                    )
                elif run_deep:
                    dims, err = _check_image_file(im_path)
                    if err is not None:
                        corrupt_files.append(
                            {"sample_id": rec.sample_id, "modality": "image", "path": str(im_path), "error": err}
                        )
                    elif dims is not None:
                        image_dims.append(dims)

            if rec.stroke_path is not None:
                st_path = resolve_asset_path(rec.stroke_path, base_dir)
                if not st_path.exists():
                    missing_files.append(
                        {"sample_id": rec.sample_id, "modality": "stroke", "path": str(st_path)}
                    )
                elif st_path.stat().st_size == 0:
                    corrupt_files.append(
                        {"sample_id": rec.sample_id, "modality": "stroke", "path": str(st_path), "error": "empty file"}
                    )
                elif run_deep:
                    err = _check_stroke_file(st_path)
                    if err is not None:
                        corrupt_files.append(
                            {"sample_id": rec.sample_id, "modality": "stroke", "path": str(st_path), "error": err}
                        )

    if check_files_exist and deep_indices is not None:
        warnings.append(
            f"Sampled deep decode on {len(deep_indices)}/{total_n} records; verified existence and non-empty bytes for all {total_n}."
        )

    duplicate_ids = sorted([sid for sid, cnt in seen_ids.items() if cnt > 1])
    if duplicate_ids:
        errors.append(f"Duplicate sample_id entries found ({len(duplicate_ids)}): {duplicate_ids[:5]}")

    # Check leakage across primary disjoint splits (train/dev/eval) and ensure smoke/pilot never overlap train.
    group_leakage_ids: List[Dict[str, Any]] = []
    primary_splits = {"train", "dev", "eval"}
    for gid, splits in sorted(group_splits.items()):
        primary_overlap = sorted(splits & primary_splits)
        if len(primary_overlap) > 1:
            group_leakage_ids.append({"group_id": gid, "splits": sorted(splits)})
        elif "train" in splits and bool(splits & {"smoke", "pilot"}):
            group_leakage_ids.append({"group_id": gid, "splits": sorted(splits)})

    if group_leakage_ids:
        errors.append(f"Group ID leakage detected across splits ({len(group_leakage_ids)} groups)")

    author_leakage_ids: List[Dict[str, Any]] = []
    for aid, splits in sorted(author_splits.items()):
        primary_overlap = sorted(splits & primary_splits)
        if len(primary_overlap) > 1:
            author_leakage_ids.append({"author_id": aid, "splits": sorted(splits)})
        elif "train" in splits and bool(splits & {"smoke", "pilot"}):
            author_leakage_ids.append({"author_id": aid, "splits": sorted(splits)})

    if author_leakage_ids:
        errors.append(f"Author ID leakage detected across splits ({len(author_leakage_ids)} authors)")
    if missing_files:
        errors.append(f"Missing files detected ({len(missing_files)})")
    if corrupt_files:
        errors.append(f"Corrupt files detected ({len(corrupt_files)})")

    n = len(records)
    caption_cov = caption_present / n if n > 0 else 0.0
    image_cov = image_present / n if n > 0 else 0.0
    stroke_cov = stroke_present / n if n > 0 else 0.0

    if n == 0:
        errors.append("Manifest contains 0 records")
    elif caption_cov < 1.0:
        warnings.append(f"Caption coverage is {caption_cov:.2%} ({caption_present}/{n})")

    def _summarize_dims(dims: List[Tuple[int, int]]) -> Dict[str, Any]:
        if not dims:
            return {"count": 0}
        ws = [d[0] for d in dims]
        hs = [d[1] for d in dims]
        return {
            "count": len(dims),
            "min_width": min(ws),
            "max_width": max(ws),
            "min_height": min(hs),
            "max_height": max(hs),
            "unique_sizes": sorted({f"{w}x{h}" for w, h in dims})[:10],
        }

    is_valid = len(errors) == 0
    return ManifestValidationReport(
        is_valid=is_valid,
        total_records=n,
        unique_ids=len(seen_ids),
        split_counts=dict(sorted(split_counts.items())),
        dataset_counts=dict(sorted(dataset_counts.items())),
        missing_files=missing_files,
        corrupt_files=corrupt_files,
        duplicate_ids=duplicate_ids,
        group_leakage_ids=group_leakage_ids,
        author_leakage_ids=author_leakage_ids,
        caption_coverage_rate=caption_cov,
        image_coverage_rate=image_cov,
        stroke_coverage_rate=stroke_cov,
        dimension_summary={
            "sketch": _summarize_dims(sketch_dims),
            "image": _summarize_dims(image_dims),
        },
        errors=errors,
        warnings=warnings,
    )
