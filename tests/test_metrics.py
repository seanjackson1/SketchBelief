"""Offline unit tests for evaluation metrics, directionality, calibration, FID guard, and aggregation."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from sketchbelief.evaluation import (
    InceptionV3FeatureExtractor,
    LPIPSScorer,
    aggregate_per_sample_metrics,
    compute_brier_score,
    compute_categorical_nll,
    compute_ece,
    compute_fid,
    compute_jensen_shannon_divergence,
    compute_kid,
    compute_multilabel_brier,
    compute_sketch_image_retrieval_similarity,
    compute_structural_edge_metrics,
    compute_within_sketch_diversity,
    get_metric_spec,
    paired_comparison,
)


def _draw_box_image(offset: int = 0) -> Image.Image:
    im = Image.new("RGB", (256, 256), (0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([60 + offset, 60 + offset, 180 + offset, 180 + offset], outline=(255, 255, 255), width=4)
    return im


def test_structural_edge_metrics_direction_and_identity() -> None:
    img_a = _draw_box_image(0)
    img_b = _draw_box_image(25)

    same = compute_structural_edge_metrics(img_a, img_a, resolution=256)
    shifted = compute_structural_edge_metrics(img_a, img_b, resolution=256)

    assert same["structural_edge_f1"].value == pytest.approx(1.0, abs=1e-6)
    assert same["structural_edge_recall_tol"].value == pytest.approx(1.0, abs=1e-6)
    assert same["structural_chamfer_l1"].value == pytest.approx(0.0, abs=1e-6)
    assert shifted["structural_edge_f1"].value is not None
    assert shifted["structural_edge_f1"].value < same["structural_edge_f1"].value  # type: ignore[operator]
    assert shifted["structural_edge_recall_tol"].value < same["structural_edge_recall_tol"].value  # type: ignore[operator]
    assert shifted["structural_chamfer_l1"].value > same["structural_chamfer_l1"].value  # type: ignore[operator]
    assert get_metric_spec("structural_edge_f1").direction == "higher_is_better"
    assert get_metric_spec("structural_edge_recall_tol").direction == "higher_is_better"
    assert get_metric_spec("structural_chamfer_l1").direction == "lower_is_better"


def test_brier_and_ece_calibration_exactness() -> None:
    # Exact Brier on [0.8, 0.2] vs target class 0 ([1, 0]) -> (0.8-1)^2 + (0.2-0)^2 = 0.08
    brier = compute_brier_score([0.8, 0.2], target=0)
    assert brier.value == pytest.approx(0.08, abs=1e-8)

    # Soft human response distribution match gives Brier = 0.0
    brier_soft = compute_brier_score([0.6, 0.4], target=[0.6, 0.4])
    assert brier_soft.value == pytest.approx(0.0, abs=1e-8)

    # ECE: all predictions confidence=0.9, accuracy=0.5 -> ECE = 0.4
    ece = compute_ece(confidences=[0.9, 0.9, 0.9, 0.9], accuracies=[1.0, 1.0, 0.0, 0.0], n_bins=10)
    assert ece.value == pytest.approx(0.4, abs=1e-8)

    # Categorical NLL & multi-label Brier proper scoring rules
    nll_hard = compute_categorical_nll([0.8, 0.2], target=0)
    assert nll_hard.value == pytest.approx(-np.log(0.8), abs=1e-8)
    nll_soft = compute_categorical_nll([0.5, 0.5], target=[0.5, 0.5])
    assert nll_soft.value == pytest.approx(np.log(2.0), abs=1e-8)
    ml_brier = compute_multilabel_brier([0.9, 0.2, 0.8], [1.0, 0.0, 1.0])
    assert ml_brier.value == pytest.approx((0.01 + 0.04 + 0.04) / 3.0, abs=1e-8)

    # New registry specs present
    assert get_metric_spec("fd_dinov2").direction == "lower_is_better"
    assert get_metric_spec("kd_dinov2").direction == "lower_is_better"
    assert get_metric_spec("categorical_nll").direction == "lower_is_better"
    assert get_metric_spec("multilabel_brier").direction == "lower_is_better"
    assert get_metric_spec("clip_sketch_image_similarity").direction == "higher_is_better"
    inc = InceptionV3FeatureExtractor(device="cpu", local_files_only=True)
    assert isinstance(inc.is_available(), bool)


def test_fid_kid_small_n_guard_and_identical_zero() -> None:
    rng = np.random.default_rng(42)
    small_a = rng.normal(size=(10, 16))
    small_b = rng.normal(size=(10, 16))

    fid_small = compute_fid(small_a, small_b, min_samples=50)
    assert fid_small.value is None
    assert fid_small.status == "not_applicable_small_n"

    kid_small = compute_kid(small_a, small_b, min_samples=20)
    assert kid_small.value is None
    assert kid_small.status == "not_applicable_small_n"

    large = rng.normal(size=(60, 16))
    fid_id = compute_fid(large, large, min_samples=50)
    assert fid_id.status == "ok"
    assert fid_id.value == pytest.approx(0.0, abs=1e-6)


def test_within_sketch_diversity_and_cluster_aggregation() -> None:
    identical = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    diverse = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert compute_within_sketch_diversity(identical).value == pytest.approx(0.0, abs=1e-8)
    assert compute_within_sketch_diversity(diverse).value == pytest.approx(1.0, abs=1e-8)

    rows_a = [
        {"sample_id": "s1", "seed_idx": 0, "status": "scored", "metrics": {"structural_edge_f1": {"value": 0.4, "status": "ok"}}},
        {"sample_id": "s1", "seed_idx": 1, "status": "scored", "metrics": {"structural_edge_f1": {"value": 0.6, "status": "ok"}}},
        {"sample_id": "s2", "seed_idx": 0, "status": "scored", "metrics": {"structural_edge_f1": {"value": 0.8, "status": "ok"}}},
    ]
    rows_b = [
        {"sample_id": "s1", "seed_idx": 0, "status": "scored", "metrics": {"structural_edge_f1": {"value": 0.5, "status": "ok"}}},
        {"sample_id": "s1", "seed_idx": 1, "status": "scored", "metrics": {"structural_edge_f1": {"value": 0.7, "status": "ok"}}},
        {"sample_id": "s2", "seed_idx": 0, "status": "scored", "metrics": {"structural_edge_f1": {"value": 0.9, "status": "ok"}}},
    ]
    agg = aggregate_per_sample_metrics(
        rows_a, attempted_count=4, generated_count=3, failed_count=1, metric_names=["structural_edge_f1"]
    )
    assert agg["counts"]["attempted"] == 4
    assert agg["counts"]["failed"] == 1
    assert agg["counts"]["unique_sketches_scored"] == 2
    # Sketch s1 mean=0.5, sketch s2 mean=0.8 -> sketch cluster mean = 0.65
    assert agg["metrics"]["structural_edge_f1"]["sketch_cluster_mean"] == pytest.approx(0.65, abs=1e-6)

    comp = paired_comparison(rows_a, rows_b, "structural_edge_f1")
    assert comp["matched_pairs"] == 3
    assert comp["matched_sketches"] == 2
    assert comp["mean_diff"] == pytest.approx(0.1, abs=1e-6)


def test_jsd_and_sketch_image_retrieval_similarity() -> None:
    p = np.array([0.7, 0.2, 0.1, 0.0])
    q = np.array([0.1, 0.6, 0.0, 0.3])

    jsd_self = compute_jensen_shannon_divergence(p, p)
    jsd_pq = compute_jensen_shannon_divergence(p, q)
    jsd_qp = compute_jensen_shannon_divergence(q, p)
    assert jsd_self.value == pytest.approx(0.0, abs=1e-8)
    assert jsd_pq.value == pytest.approx(jsd_qp.value, abs=1e-8)
    assert 0.0 < jsd_pq.value <= 1.0

    # Disjoint distributions reach JSD == 1.0 (base-2 normalized)
    jsd_disjoint = compute_jensen_shannon_divergence([1.0, 0.0], [0.0, 1.0])
    assert jsd_disjoint.value == pytest.approx(1.0, abs=1e-8)

    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0])
    assert compute_sketch_image_retrieval_similarity(e1, e1).value == pytest.approx(1.0, abs=1e-8)
    assert compute_sketch_image_retrieval_similarity(e1, e2).value == pytest.approx(0.0, abs=1e-8)

    scorer = LPIPSScorer(device="cpu", local_files_only=True)
    img_a = _draw_box_image(0)
    missing_res = scorer.score(img_a, None)
    assert missing_res.status == "not_applicable"
    if scorer.is_available():
        same_res = scorer.score(img_a, img_a)
        assert same_res.status == "ok" and same_res.value == pytest.approx(0.0, abs=1e-5)
        diff_res = scorer.score(img_a, _draw_box_image(40))
        assert diff_res.status == "ok" and diff_res.value is not None and diff_res.value > 0.01
