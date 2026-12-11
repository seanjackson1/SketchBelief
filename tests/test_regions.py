"""Stroke-cluster region assembly without a diffusion model."""

from __future__ import annotations

import numpy as np

from sketchbelief.beliefs.regions import (
    assemble_token_ids,
    cluster_strokes,
    roll_assignment,
    weighted_kmeans,
)


class _FakeTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False, truncation=True, max_length=77):
        del add_special_tokens, truncation
        ids = [10 + (ord(ch) % 17) for ch in text[:max_length]]
        return type("Out", (), {"input_ids": ids})()


def test_kmeans_labels_cover_separated_points():
    points = np.array([[0.0, 0.0], [0.2, 0.1], [10.0, 10.0], [10.2, 9.8]], dtype=np.float64)
    weights = np.ones(4)
    labels = weighted_kmeans(points, weights, k=2, seed=0)
    assert set(labels.tolist()) == {0, 1}
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]


def test_cluster_strokes_drops_empty_and_groups_far_strokes():
    strokes = [
        [[0.0, 0.0], [1.0, 0.0]],
        [[0.5, 0.2], [0.7, 0.4]],
        [],
        [[40.0, 40.0], [42.0, 41.0]],
    ]
    groups = cluster_strokes(strokes, n_regions=2, seed=0)
    flat = sorted(i for group in groups for i in group)
    assert flat == [0, 1, 3]
    assert len(groups) == 2


def test_roll_assignment_is_a_derangement():
    assert roll_assignment(1) == [0]
    rolled = roll_assignment(3)
    assert rolled == [1, 2, 0]
    assert all(rolled[i] != i for i in range(3))


def test_assemble_token_ids_keeps_phrase_span_inside_context():
    ids, spans, prompt = assemble_token_ids(_FakeTokenizer(), "two bears in grass", [", a bear"], max_length=77)
    assert len(ids) == 77
    assert ids[0] == 1 and 2 in ids
    assert spans[0]
    assert prompt.endswith(", a bear")
    piece = _FakeTokenizer()(", a bear", max_length=8).input_ids
    assert ids[spans[0][0] : spans[0][-1] + 1] == piece
