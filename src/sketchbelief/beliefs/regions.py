"""Stroke-cluster region beliefs: geometry, prompt assembly, and mask alignment.

Regions are groups of strokes. Each region carries one concept phrase and a spatial
mask. The global scene prompt stays intact. Extra phrases are tokenized so their
cross-attention can be restricted to that region's mask. Shuffling reassigns phrases
to masks and leaves the prompt text unchanged.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def stroke_centroids(strokes: Sequence[Sequence[Sequence[float]]]) -> Tuple[np.ndarray, np.ndarray]:
    """Return centroid [N, 2] and length weight [N] for strokes that have at least one point."""
    centers: List[List[float]] = []
    weights: List[float] = []
    for stroke in strokes:
        if not stroke:
            continue
        pts = np.asarray([[float(p[0]), float(p[1])] for p in stroke], dtype=np.float64)
        if pts.size == 0:
            continue
        centers.append(pts.mean(axis=0).tolist())
        if len(pts) == 1:
            weights.append(1.0)
        else:
            weights.append(float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) + 1.0)
    if not centers:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.asarray(centers, dtype=np.float64), np.asarray(weights, dtype=np.float64)


def weighted_kmeans(points: np.ndarray, weights: np.ndarray, k: int, seed: int = 0, iters: int = 25) -> np.ndarray:
    """Deterministic weighted k-means. Returns an int label per point."""
    n = int(points.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    k = int(max(1, min(k, n)))
    rng = np.random.default_rng(seed)
    # Farthest-point init so repeated nearby strokes do not collapse every center.
    first = int(np.argmax(weights)) if weights.size else 0
    chosen = [first]
    for _ in range(1, k):
        dist = ((points[:, None, :] - points[chosen][None, :, :]) ** 2).sum(axis=-1).min(axis=1)
        dist[chosen] = -1.0
        # Break remaining ties with the seed so the labeling does not depend on input order alone.
        jitter = rng.random(n) * 1e-6
        chosen.append(int(np.argmax(dist + jitter)))
    centers = points[chosen].copy()
    labels = np.zeros((n,), dtype=np.int64)
    for _ in range(iters):
        d2 = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        labels = np.argmin(d2, axis=1).astype(np.int64)
        for j in range(k):
            sel = labels == j
            if not np.any(sel):
                labels[int(np.argmax(d2[:, j]))] = j
                sel = labels == j
            w = weights[sel]
            centers[j] = (points[sel] * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-8)
    return labels


def cluster_strokes(strokes: Sequence[Sequence[Sequence[float]]], n_regions: int = 4, seed: int = 0) -> List[List[int]]:
    """Group stroke indices into at most ``n_regions`` clusters. Empty clusters are dropped."""
    kept: List[int] = []
    kept_strokes: List[Sequence[Sequence[float]]] = []
    for i, stroke in enumerate(strokes):
        if stroke:
            kept.append(i)
            kept_strokes.append(stroke)
    points, weights = stroke_centroids(kept_strokes)
    if points.shape[0] == 0:
        return []
    labels = weighted_kmeans(points, weights, k=n_regions, seed=seed)
    groups: List[List[int]] = []
    for j in range(int(labels.max()) + 1 if labels.size else 0):
        members = [kept[i] for i in np.nonzero(labels == j)[0].tolist()]
        if members:
            groups.append(members)
    return groups


def concept_phrase(concept: str) -> str:
    """Short noun phrase appended to the global caption."""
    text = " ".join(concept.strip().split())
    article = "an" if text[:1].lower() in {"a", "e", "i", "o", "u"} else "a"
    return f", {article} {text}"


def roll_assignment(n: int) -> List[int]:
    """Derangement by a one-step roll. ``n == 1`` stays put, which the caller records."""
    if n <= 1:
        return list(range(n))
    return [(i + 1) % n for i in range(n)]


def assemble_token_ids(
    tokenizer: Any,
    global_prompt: str,
    phrases: Sequence[str],
    max_length: int = 77,
) -> Tuple[List[int], List[List[int]], str]:
    """Concatenate the global prompt with regional phrases and return token spans.

    Spans index the regional phrase tokens inside the final 77-length id sequence,
    including the BOS offset. Phrases that would overflow the context are dropped.
    """
    bos = int(tokenizer.bos_token_id)
    eos = int(tokenizer.eos_token_id)
    pad = int(tokenizer.pad_token_id)
    global_ids = list(
        tokenizer(
            global_prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length - 2,
        ).input_ids
    )
    ids: List[int] = [bos, *global_ids]
    spans: List[List[int]] = []
    used: List[str] = []
    for phrase in phrases:
        piece = list(
            tokenizer(
                phrase,
                add_special_tokens=False,
                truncation=True,
                max_length=8,
            ).input_ids
        )
        if not piece or len(ids) + len(piece) + 1 >= max_length:
            spans.append([])
            continue
        start = len(ids)
        ids.extend(piece)
        spans.append(list(range(start, start + len(piece))))
        used.append(phrase)
    ids.append(eos)
    if len(ids) > max_length:
        ids = ids[: max_length - 1] + [eos]
    ids.extend([pad] * (max_length - len(ids)))
    prompt = global_prompt + "".join(used)
    return ids, spans, prompt
