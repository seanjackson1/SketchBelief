"""Offline unit tests for dataset manifests, split isolation, preprocessing, and stroke prefixes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sketchbelief.data import (
    ManifestRecord,
    compute_manifest_hash,
    create_grouped_splits,
    extract_stroke_prefix,
    generate_synthetic_fixture_dataset,
    load_stroke_data,
    preprocess_sketch,
    read_manifest,
    sample_cohort,
    validate_manifest,
    write_manifest,
)


def test_synthetic_fixture_and_manifest_validation(tmp_path: Path) -> None:
    manifest_path, records = generate_synthetic_fixture_dataset(tmp_path, n_samples=10, seed=42)
    loaded = read_manifest(manifest_path)
    assert len(loaded) == 10
    assert compute_manifest_hash(manifest_path) == compute_manifest_hash(manifest_path)

    report = validate_manifest(loaded, root_dir=tmp_path, check_files_exist=True)
    assert report.is_valid
    assert report.unique_ids == 10
    assert report.duplicate_ids == []
    assert report.group_leakage_ids == []
    assert report.missing_files == []
    assert report.corrupt_files == []
    assert report.caption_coverage_rate == 1.0


def test_validate_manifest_catches_duplicates_missing_corrupt_and_leakage(tmp_path: Path) -> None:
    good_img = tmp_path / "good.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(good_img)
    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_bytes(b"not a real png")

    recs = [
        ManifestRecord(
            sample_id="s1",
            dataset="synthetic_fixture",
            split="train",
            sketch_path="good.png",
            group_id="shared_grp",
            author_id="author_leak",
            captions=["a sketch"],
        ),
        ManifestRecord(
            sample_id="s1",  # duplicate ID
            dataset="synthetic_fixture",
            split="eval",  # leakage on shared_grp and author_leak
            sketch_path="corrupt.png",  # corrupt file
            group_id="shared_grp",
            author_id="author_leak",
            captions=[],
        ),
        ManifestRecord(
            sample_id="s2",
            dataset="synthetic_fixture",
            split="eval",
            sketch_path="does_not_exist.png",  # missing file
            group_id="grp_2",
            author_id="author_ok",
            captions=["another"],
        ),
    ]
    rep = validate_manifest(recs, root_dir=tmp_path, check_files_exist=True)
    assert not rep.is_valid
    assert "s1" in rep.duplicate_ids
    assert len(rep.group_leakage_ids) == 1
    assert len(rep.author_leakage_ids) == 1
    assert rep.author_leakage_ids[0]["author_id"] == "author_leak"
    assert len(rep.missing_files) == 1
    assert len(rep.corrupt_files) == 1


def test_grouped_splits_and_cohort_sampling_determinism(tmp_path: Path) -> None:
    recs = []
    for i in range(20):
        recs.append(
            ManifestRecord(
                sample_id=f"id_{i:02d}",
                dataset="fs_coco",
                split="train",
                sketch_path=f"sk_{i}.png",
                group_id=f"grp_{i // 2}",  # 2 sketches per shared photo group
                metadata={"bucket": "a" if i % 2 == 0 else "b"},
            )
        )
    splits = create_grouped_splits(recs, train_frac=0.7, dev_frac=0.1, eval_frac=0.2, seed=42)
    train_g = {r.group_id for r in splits["train"]}
    dev_g = {r.group_id for r in splits["dev"]}
    eval_g = {r.group_id for r in splits["eval"]}
    assert train_g.isdisjoint(dev_g)
    assert train_g.isdisjoint(eval_g)
    assert dev_g.isdisjoint(eval_g)

    # Also ensure disjoint author_id even when group_id is unique per record (FS-COCO structure)
    author_recs = [
        ManifestRecord(
            sample_id=f"u_{i:02d}",
            dataset="fs_coco",
            split="train",
            sketch_path=f"sk_{i}.png",
            group_id=f"unique_grp_{i:02d}",
            author_id=f"auth_{i // 4}",
        )
        for i in range(20)
    ]
    a_splits = create_grouped_splits(author_recs, train_frac=0.6, dev_frac=0.2, eval_frac=0.2, seed=42)
    ta = {r.author_id for r in a_splits["train"]}
    da = {r.author_id for r in a_splits["dev"]}
    ea = {r.author_id for r in a_splits["eval"]}
    assert ta.isdisjoint(da) and ta.isdisjoint(ea) and da.isdisjoint(ea)

    c1 = sample_cohort(recs, n=6, seed=42, stratify_key="bucket", target_split="pilot")
    c2 = sample_cohort(recs, n=6, seed=42, stratify_key="bucket", target_split="pilot")
    assert [r.sample_id for r in c1] == [r.sample_id for r in c2]
    assert len(c1) == 6
    assert all(r.split == "pilot" for r in c1)


def test_preprocess_sketch_polarity_and_letterbox_transform() -> None:
    # Black stroke on white non-square 400x200 canvas
    arr = np.full((200, 400), 255, dtype=np.uint8)
    arr[95:105, 50:350] = 0
    raw = Image.fromarray(arr, mode="L")

    out_img, tensor, xform = preprocess_sketch(
        raw, resolution=512, line_polarity="white_on_black", pad_mode="letterbox"
    )
    assert out_img.size == (512, 512)
    assert tensor.shape == (3, 512, 512)
    assert xform.polarity_inverted is True
    assert xform.pad_top == 128
    assert xform.pad_left == 0
    # Center stroke row should now be bright white (~1.0), corners black (~0.0)
    assert float(tensor[:, 256, 256].mean().item()) > 0.8
    assert float(tensor[:, 10, 10].mean().item()) < 0.05


def test_stroke_prefix_extraction_and_raster_rejection(tmp_path: Path) -> None:
    manifest_path, records = generate_synthetic_fixture_dataset(tmp_path, n_samples=2, seed=7)
    stroke_path = tmp_path / str(records[0].stroke_path)
    stroke_data = load_stroke_data(stroke_path)
    total = len(stroke_data["strokes"])
    assert total >= 2

    prefix = extract_stroke_prefix(stroke_data, prefix_fraction=0.5)
    assert prefix["kept_strokes"] < total
    assert len(prefix["strokes"]) == prefix["kept_strokes"]

    with pytest.raises(ValueError, match="Cannot infer temporal stroke prefixes"):
        extract_stroke_prefix(None, prefix_fraction=0.5)
