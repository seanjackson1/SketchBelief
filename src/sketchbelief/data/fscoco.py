"""FS-COCO dataset adapter (Chowdhury et al., ECCV 2022, arXiv:2203.02113)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .manifest import ManifestRecord


class DatasetNotFoundError(FileNotFoundError):
    """Raised when an expected external dataset directory is missing locally."""


def load_fscoco_records(
    root_dir: str | Path,
    split: Optional[str] = None,
) -> List[ManifestRecord]:
    """Load FS-COCO paired sketch, MS-COCO image, caption, and stroke records.

    Expected canonical layout under `root_dir`:
      - `sketches/` (PNG or SVG/JSON strokes)
      - `images/` (MS-COCO reference photos)
      - `captions.json` or `annotations.jsonl`
      - optional `splits.json` (official 70/30 per-user split: 7,000 train / 3,000 test)
    """
    root = Path(root_dir)
    if not root.exists():
        raise DatasetNotFoundError(
            f"FS-COCO dataset directory not found at '{root}'. "
            "Acquire FS-COCO (CC BY-NC 4.0; Chowdhury et al., ECCV 2022, arXiv:2203.02113) "
            "from the official SketchX release and place it under data/fs_coco/."
        )

    annotations_jsonl = root / "annotations.jsonl"
    annotations_json = root / "annotations.json"
    if annotations_jsonl.exists():
        raw_items = [
            json.loads(line)
            for line in annotations_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif annotations_json.exists():
        raw_items = json.loads(annotations_json.read_text(encoding="utf-8"))
    else:
        raise DatasetNotFoundError(
            f"FS-COCO directory '{root}' exists, but neither annotations.jsonl nor annotations.json was found."
        )

    records: List[ManifestRecord] = []
    for item in raw_items:
        rec_split = str(item.get("split", "eval"))
        if rec_split == "test":
            rec_split = "eval"
        elif rec_split == "val":
            rec_split = "dev"
        if split is not None and rec_split != split:
            continue

        sample_id = str(item["sample_id"])
        group_id = str(item.get("image_id") or item.get("group_id") or sample_id)
        raw_author = item.get("author_id") or item.get("user_id") or item.get("drawer_id")
        author_id = str(raw_author) if raw_author is not None else None
        captions = item.get("captions") or ([item["caption"]] if item.get("caption") else [])
        meta: Dict[str, Any] = {
            k: v
            for k, v in item.items()
            if k not in {"sample_id", "split", "sketch_path", "image_path", "captions", "caption", "stroke_path", "group_id", "author_id"}
        }
        records.append(
            ManifestRecord(
                sample_id=sample_id,
                dataset="fs_coco",
                split=rec_split,
                sketch_path=str(item["sketch_path"]),
                image_path=str(item["image_path"]) if item.get("image_path") else None,
                captions=[str(c) for c in captions],
                stroke_path=str(item["stroke_path"]) if item.get("stroke_path") else None,
                group_id=group_id,
                author_id=author_id,
                metadata=meta,
            )
        )
    return records
