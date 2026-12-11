"""Deterministic grouped dataset splitting and cohort sampling."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

from .manifest import ManifestRecord


def _stable_group_key(group_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).hexdigest()


def create_grouped_splits(
    records: Sequence[ManifestRecord],
    train_frac: float = 0.7,
    dev_frac: float = 0.1,
    eval_frac: float = 0.2,
    seed: int = 42,
) -> Dict[str, List[ManifestRecord]]:
    """Assign records to train/dev/eval splits preventing both group_id and author_id leakage."""
    total_frac = train_frac + dev_frac + eval_frac
    if abs(total_frac - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0, got {total_frac}")

    n = len(records)
    if n == 0:
        return {"train": [], "dev": [], "eval": []}

    # Union-Find over record indices connected by shared group_id or shared author_id.
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    group_rep: Dict[str, int] = {}
    author_rep: Dict[str, int] = {}
    for idx, rec in enumerate(records):
        g_first = group_rep.setdefault(rec.group_id, idx)
        _union(idx, g_first)
        if rec.author_id is not None and str(rec.author_id).strip():
            aid = str(rec.author_id).strip()
            a_first = author_rep.setdefault(aid, idx)
            _union(idx, a_first)

    comp_records: Dict[int, List[ManifestRecord]] = defaultdict(list)
    for idx, rec in enumerate(records):
        comp_records[_find(idx)].append(rec)

    # Canonical component key for deterministic cross-platform split ordering.
    groups: Dict[str, List[ManifestRecord]] = {}
    for _, recs_in_comp in comp_records.items():
        comp_key = "|".join(sorted({r.group_id for r in recs_in_comp})[:1]) + "::" + min(r.sample_id for r in recs_in_comp)
        groups[comp_key] = recs_in_comp

    ordered_gids = sorted(groups.keys(), key=lambda gid: (_stable_group_key(gid, seed), gid))
    n_groups = len(ordered_gids)
    n_train = int(round(n_groups * train_frac))
    n_dev = int(round(n_groups * dev_frac))
    if n_groups >= 3:
        n_train = max(1, min(n_groups - 2, n_train))
        n_dev = max(1, min(n_groups - n_train - 1, n_dev))

    split_map: Dict[str, List[ManifestRecord]] = {"train": [], "dev": [], "eval": []}
    for idx, gid in enumerate(ordered_gids):
        if idx < n_train:
            split_name = "train"
        elif idx < n_train + n_dev:
            split_name = "dev"
        else:
            split_name = "eval"
        for rec in groups[gid]:
            split_map[split_name].append(rec.model_copy(update={"split": split_name}))

    for split_name in split_map:
        split_map[split_name].sort(key=lambda r: r.sample_id)
    return split_map


def sample_cohort(
    records: Sequence[ManifestRecord],
    n: int,
    seed: int = 42,
    stratify_key: Optional[str] = None,
    target_split: Optional[str] = None,
) -> List[ManifestRecord]:
    """Deterministically sample a fixed-size cohort, optionally stratified by metadata key."""
    if n <= 0:
        raise ValueError(f"Cohort size n must be positive, got {n}")
    if len(records) < n:
        raise ValueError(f"Requested cohort size {n} exceeds available records ({len(records)})")

    def _sort_token(rec: ManifestRecord) -> str:
        return hashlib.sha256(f"{seed}:{rec.sample_id}".encode("utf-8")).hexdigest()

    if stratify_key is None:
        ordered = sorted(records, key=lambda r: (_sort_token(r), r.sample_id))
        chosen = ordered[:n]
    else:
        buckets: Dict[str, List[ManifestRecord]] = defaultdict(list)
        for rec in records:
            bval = str(rec.metadata.get(stratify_key, "default"))
            buckets[bval].append(rec)
        for bval in buckets:
            buckets[bval].sort(key=lambda r: (_sort_token(r), r.sample_id))

        chosen = []
        bucket_names = sorted(buckets.keys())
        idx_per_bucket = {b: 0 for b in bucket_names}
        while len(chosen) < n:
            progressed = False
            for b in bucket_names:
                if idx_per_bucket[b] < len(buckets[b]) and len(chosen) < n:
                    chosen.append(buckets[b][idx_per_bucket[b]])
                    idx_per_bucket[b] += 1
                    progressed = True
            if not progressed:
                break

    chosen.sort(key=lambda r: r.sample_id)
    if target_split is not None:
        chosen = [r.model_copy(update={"split": target_split}) for r in chosen]
    return chosen
