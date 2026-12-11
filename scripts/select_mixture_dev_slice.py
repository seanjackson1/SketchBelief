#!/usr/bin/env python3
"""Write an author-stratified 50-sketch slice for the mixture temperature search."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sketchbelief.data import read_manifest, write_manifest


def select_author_stratified(records, n: int, seed: int):
    by_author = defaultdict(list)
    for record in records:
        by_author[str(record.author_id or record.group_id)].append(record)
    authors = sorted(by_author)
    # Rotate each author's list by a stable offset so the slice is not the first files on disk.
    for offset, author in enumerate(authors):
        rows = by_author[author]
        shift = (seed + offset) % len(rows)
        by_author[author] = rows[shift:] + rows[:shift]
    chosen = []
    while len(chosen) < n and any(by_author.values()):
        for author in authors:
            bucket = by_author[author]
            if not bucket or len(chosen) >= n:
                continue
            chosen.append(bucket.pop(0))
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description="Select an author-stratified dev slice.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = read_manifest(args.manifest)
    chosen = select_author_stratified(records, args.n, args.seed)
    if len(chosen) < args.n:
        raise SystemExit(f"Requested {args.n} sketches but the manifest only yielded {len(chosen)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(chosen, args.out)
    print(f"Wrote {len(chosen)} sketches from {len({r.author_id for r in chosen})} authors to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
