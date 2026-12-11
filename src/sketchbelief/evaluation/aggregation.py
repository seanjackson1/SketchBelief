"""Statistical aggregation, sketch-level cluster bootstrap CIs, and paired comparisons."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _cluster_bootstrap_ci(
    cluster_means: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[float]]:
    n = cluster_means.size
    if n < 2:
        return None, None
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot[b] = float(np.mean(cluster_means[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def aggregate_per_sample_metrics(
    per_sample_rows: Sequence[Dict[str, Any]],
    attempted_count: int,
    generated_count: int,
    failed_count: int,
    metric_names: Sequence[str],
    distribution_metrics: Optional[Dict[str, Dict[str, Any]]] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate per-sample and per-sketch metrics without inflating multi-seed sample size."""
    scored_rows = [r for r in per_sample_rows if r.get("status") == "scored"]
    unique_sketches = {r["sample_id"] for r in scored_rows}

    metrics_summary: Dict[str, Any] = {}
    for m_name in metric_names:
        valid_vals: List[float] = []
        by_sketch: Dict[str, List[float]] = defaultdict(list)
        na_reasons: Dict[str, int] = defaultdict(int)

        for row in scored_rows:
            m_entry = row.get("metrics", {}).get(m_name)
            if not isinstance(m_entry, dict):
                na_reasons["missing"] += 1
                continue
            val = m_entry.get("value")
            if val is not None and m_entry.get("status") == "ok" and math.isfinite(float(val)):
                fval = float(val)
                valid_vals.append(fval)
                by_sketch[str(row["sample_id"])].append(fval)
            else:
                reason = str(m_entry.get("status") or "not_applicable")
                na_reasons[reason] += 1

        if valid_vals:
            arr = np.asarray(valid_vals, dtype=np.float64)
            sketch_means = np.asarray([np.mean(v) for v in by_sketch.values()], dtype=np.float64)
            ci_lo, ci_hi = _cluster_bootstrap_ci(sketch_means, n_bootstrap=n_bootstrap, seed=seed)
            q25, q75 = np.percentile(arr, [25.0, 75.0])
            metrics_summary[m_name] = {
                "status": "ok",
                "valid_outputs_n": int(arr.size),
                "unique_sketches_n": int(len(by_sketch)),
                "na_count": int(sum(na_reasons.values())),
                "na_reasons": dict(sorted(na_reasons.items())),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
                "sketch_cluster_mean": float(np.mean(sketch_means)),
                "sketch_cluster_std": float(np.std(sketch_means, ddof=1)) if sketch_means.size > 1 else 0.0,
                "median": float(np.median(arr)),
                "iqr": float(q75 - q25),
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
            }
        else:
            metrics_summary[m_name] = {
                "status": "not_applicable",
                "valid_outputs_n": 0,
                "unique_sketches_n": 0,
                "na_count": int(sum(na_reasons.values())),
                "na_reasons": dict(sorted(na_reasons.items())),
                "mean": None,
                "std": None,
                "sketch_cluster_mean": None,
                "sketch_cluster_std": None,
                "median": None,
                "iqr": None,
                "ci95_low": None,
                "ci95_high": None,
            }

    if distribution_metrics:
        for d_name, d_payload in distribution_metrics.items():
            metrics_summary[d_name] = d_payload

    return {
        "counts": {
            "attempted": int(attempted_count),
            "generated": int(generated_count),
            "scored": int(len(scored_rows)),
            "failed": int(failed_count),
            "unique_sketches_scored": int(len(unique_sketches)),
        },
        "metrics": metrics_summary,
    }


def paired_comparison(
    rows_baseline: Sequence[Dict[str, Any]],
    rows_variant: Sequence[Dict[str, Any]],
    metric_name: str,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired sketch-clustered difference (variant - baseline) and exact t/sign-flip test."""
    map_a = {
        (str(r["sample_id"]), int(r.get("seed_idx", 0))): r.get("metrics", {}).get(metric_name, {})
        for r in rows_baseline
        if r.get("status") == "scored"
    }
    map_b = {
        (str(r["sample_id"]), int(r.get("seed_idx", 0))): r.get("metrics", {}).get(metric_name, {})
        for r in rows_variant
        if r.get("status") == "scored"
    }
    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))

    diffs_by_sketch: Dict[str, List[float]] = defaultdict(list)
    pair_diffs: List[float] = []
    for key in common_keys:
        va = map_a[key]
        vb = map_b[key]
        if (
            va.get("status") == "ok"
            and vb.get("status") == "ok"
            and va.get("value") is not None
            and vb.get("value") is not None
        ):
            d = float(vb["value"]) - float(va["value"])
            pair_diffs.append(d)
            diffs_by_sketch[key[0]].append(d)

    if not pair_diffs:
        return {
            "metric": metric_name,
            "matched_pairs": 0,
            "matched_sketches": 0,
            "mean_diff": None,
            "status": "not_applicable",
        }

    sketch_deltas = np.asarray([np.mean(v) for v in diffs_by_sketch.values()], dtype=np.float64)
    n_sk = sketch_deltas.size
    mean_d = float(np.mean(sketch_deltas))
    std_d = float(np.std(sketch_deltas, ddof=1)) if n_sk > 1 else 0.0
    se_d = std_d / math.sqrt(n_sk) if n_sk > 1 else 0.0
    t_stat = mean_d / se_d if se_d > 1e-12 else None
    ci_lo, ci_hi = _cluster_bootstrap_ci(sketch_deltas, n_bootstrap=n_bootstrap, seed=seed)

    # Exact or Monte Carlo paired sign-flip p-value at sketch level
    rng = np.random.Generator(np.random.PCG64(seed))
    n_perm = 2000
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n_sk))
    perm_means = np.mean(signs * sketch_deltas[None, :], axis=1)
    p_perm = float(np.mean(np.abs(perm_means) >= abs(mean_d)))

    return {
        "metric": metric_name,
        "status": "ok",
        "matched_pairs": len(pair_diffs),
        "matched_sketches": int(n_sk),
        "mean_diff": mean_d,
        "std_diff": std_d,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "paired_t_stat": t_stat,
        "sign_flip_p_value": p_perm,
    }
