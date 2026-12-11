"""SEVA dataset adapter (Mukherjee et al., 2023, arXiv:2312.03035).

SEVA captures recognition-response distributions over ~90,000 sketches across 128 concepts.
Per project integrity rules, SEVA is kept strictly separate from FS-COCO scene generation
and never used to fabricate per-sketch FS-COCO labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from .fscoco import DatasetNotFoundError
from .manifest import ManifestRecord


def load_seva_records(
    root_dir: str | Path,
    split: Optional[str] = None,
) -> List[ManifestRecord]:
    """Load SEVA concept-level sketch recognition distribution records."""
    root = Path(root_dir)
    if not root.exists():
        raise DatasetNotFoundError(
            f"SEVA dataset directory not found at '{root}'. "
            "Acquire SEVA (Mukherjee et al., 2023, arXiv:2312.03035) from the official "
            "Cognitive Tools Lab / OSF release and place it under data/seva/."
        )

    metadata_file = root / "seva_records.jsonl"
    if not metadata_file.exists():
        raise DatasetNotFoundError(
            f"SEVA directory '{root}' exists, but 'seva_records.jsonl' was not found."
        )

    records: List[ManifestRecord] = []
    for line in metadata_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        rec_split = str(item.get("split", "eval"))
        if split is not None and rec_split != split:
            continue
        records.append(
            ManifestRecord(
                sample_id=str(item["sample_id"]),
                dataset="seva",
                split=rec_split,
                sketch_path=str(item["sketch_path"]),
                image_path=None,
                captions=[str(item["target_concept"])] if item.get("target_concept") else [],
                stroke_path=str(item["stroke_path"]) if item.get("stroke_path") else None,
                group_id=str(item.get("group_id") or item["sample_id"]),
                metadata={
                    "target_concept": item.get("target_concept"),
                    "human_response_dist": item.get("human_response_dist"),
                    "sparsity_level": item.get("sparsity_level"),
                },
            )
        )
    return records
