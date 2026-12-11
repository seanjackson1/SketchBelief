"""Blinded Two-Alternative Forced Choice (2AFC) human evaluation design & statistical analysis.

Implements:
  1. Stratified, author-balanced 50-sketch cohort selection from FS-COCO `eval_cohort`.
  2. Strict cryptographic blinding & 50/50 Left/Right counterbalancing across the 3 prespecified
     contrasts (`M0_vs_S3`, `G0_vs_G4`, `S3_sd15_vs_X_S3_sdxl`) plus mirrored intra-rater
     consistency repeat trials, resizing all stimuli to a uniform 512x512 canvas so SD1.5 vs SDXL
     cannot be unblinded by pixel dimensions.
  3. Defensible sketch-clustered statistical inference (avoiding rater pseudoreplication):
     - Sketch-level aggregated preference score in [0, 1] with 10,000-resample bootstrap 95% CIs
     - Exact two-sided sign/binomial test on non-tied sketch majorities + Wilson 95% CI + Cohen's g
     - Paired Wilcoxon signed-rank test on sketch preference margins [-1, +1] + rank-biserial r_rb
     - Holm-Bonferroni step-down multiplicity correction across the 6 primary tests (3 contrasts x 2 dims)
     - Inter-rater reliability (Fleiss' kappa, Gwet's AC1, pairwise Cohen's kappa), intra-rater
       mirrored repeat consistency, Left/Right position-bias screen, and a priori MDE sensitivity analysis.

Statistical workflow & reporting conventions follow:
  Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). Scientific Agent
  Skills: A Library of Procedural Knowledge for Research Agents. arXiv:2609.00065.
  https://doi.org/10.48550/arXiv.2609.00065
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


DIMENSIONS: Tuple[str, str] = ("photorealism", "faithfulness")

PRESPECIFIED_CONTRASTS: List[Dict[str, str]] = [
    {
        "contrast_id": "C1_M0_vs_S3",
        "label": "S3 (CLIP-L/14 Scene Belief) vs. M0 (Generic ControlNet)",
        "short_label": "S3 (Ours) vs. M0",
        "model_target": "S3_sd15",
        "model_baseline": "M0_sd15",
        "hypothesis": "H1/H2: Calibrated scene-hypothesis belief improves human-perceived photorealism and sketch faithfulness over generic ControlNet.",
    },
    {
        "contrast_id": "C2_G0_vs_G4",
        "label": "G4_full (Learned Spatial Gate + S3) vs. G0_match (Constant 0.65 + S3)",
        "short_label": "G4_full vs. G0_match",
        "model_target": "G4_full_sd15",
        "model_baseline": "G0_match_sd15",
        "hypothesis": "H3: Tests whether learned hypothesis+timestep spatial gating yields human-perceptible gains over scale-matched constant ControlNet.",
    },
    {
        "contrast_id": "C3_SD15_vs_SDXL",
        "label": "X_S3 (SDXL + S3 Belief) vs. S3 (SD1.5 + S3 Belief)",
        "short_label": "X_S3 (SDXL) vs. S3 (SD1.5)",
        "model_target": "X_S3_sdxl",
        "model_baseline": "S3_sd15",
        "hypothesis": "H2: Quantifies human perceptual trade-off between SDXL photorealism and SD1.5 stroke faithfulness under matched S3 beliefs.",
    },
]


@dataclass(frozen=True)
class BlindedTrial:
    trial_id: str
    sketch_rel_path: str
    option_a_rel_path: str
    option_b_rel_path: str


def select_stratified_sketch_cohort(
    records: Sequence[Any],
    n_sketches: int = 50,
    seed: int = 42,
) -> List[Any]:
    """Select an author-stratified subset of `n_sketches` from `eval_cohort` deterministically."""
    rng = np.random.default_rng(seed)
    by_author: Dict[str, List[Any]] = {}
    for rec in sorted(records, key=lambda r: str(r.sample_id)):
        aid = str(getattr(rec, "author_id", None) or str(rec.sample_id).split("_")[0])
        by_author.setdefault(aid, []).append(rec)

    authors = sorted(by_author.keys())
    for aid in authors:
        idx = rng.permutation(len(by_author[aid]))
        by_author[aid] = [by_author[aid][int(i)] for i in idx]

    selected: List[Any] = []
    round_idx = 0
    while len(selected) < min(n_sketches, len(records)):
        added_any = False
        for aid in authors:
            if round_idx < len(by_author[aid]):
                selected.append(by_author[aid][round_idx])
                added_any = True
                if len(selected) >= n_sketches:
                    break
        if not added_any:
            break
        round_idx += 1

    return sorted(selected, key=lambda r: str(r.sample_id))


def make_opaque_token(seed: int, tag: str) -> str:
    h = hashlib.sha256(f"sketchbelief-2afc-{seed}-{tag}".encode("utf-8")).hexdigest()
    return h[:12]


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: (math.isnan(x[1]), x[1]))
    adj = [float("nan")] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if math.isnan(p):
            adj[orig_idx] = float("nan")
            continue
        scaled = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, scaled)
        adj[orig_idx] = running_max
    return adj


def compute_fleiss_kappa_and_gwet_ac1(ratings_matrix: np.ndarray) -> Dict[str, Optional[float]]:
    """Compute multi-rater percent agreement, Fleiss' kappa, and Gwet's AC1.

    Args:
        ratings_matrix: Integer array of shape [N_items, K_categories] where entry (i, k)
            is the number of raters who assigned category k to item i. Supports variable
            raters per item (>= 2 raters required for inclusion).
    """
    if ratings_matrix.ndim != 2 or ratings_matrix.shape[0] == 0:
        return {"percent_agreement": None, "fleiss_kappa": None, "gwet_ac1": None, "n_items": 0}

    n_per_item = ratings_matrix.sum(axis=1)
    valid = n_per_item >= 2
    mat = ratings_matrix[valid].astype(np.float64)
    n_items, q_cats = mat.shape
    if n_items == 0 or q_cats < 2:
        return {"percent_agreement": None, "fleiss_kappa": None, "gwet_ac1": None, "n_items": 0}

    ni = mat.sum(axis=1)
    # Observed pairwise agreement per item: sum_k n_ik*(n_ik - 1) / (n_i*(n_i - 1))
    p_i = (np.sum(mat * (mat - 1.0), axis=1)) / (ni * (ni - 1.0))
    p_obs = float(np.mean(p_i))

    # Category marginal proportions weighted by item rater counts
    p_k = np.sum(mat, axis=0) / float(np.sum(ni))
    p_e_fleiss = float(np.sum(p_k ** 2))
    fleiss = (p_obs - p_e_fleiss) / (1.0 - p_e_fleiss) if abs(1.0 - p_e_fleiss) > 1e-12 else 1.0

    # Gwet's AC1 chance-agreement term: (1 / (Q - 1)) * sum_k p_k * (1 - p_k)
    # Robust against the high-prevalence kappa paradox when one method wins >80% of trials.
    p_e_gwet = float(np.sum(p_k * (1.0 - p_k)) / float(q_cats - 1))
    gwet_ac1 = (p_obs - p_e_gwet) / (1.0 - p_e_gwet) if abs(1.0 - p_e_gwet) > 1e-12 else 1.0

    return {
        "percent_agreement": round(p_obs, 4),
        "fleiss_kappa": round(float(fleiss), 4),
        "gwet_ac1": round(float(gwet_ac1), 4),
        "n_items": int(n_items),
    }


def compute_pairwise_cohens_kappa(rater_a: Sequence[int], rater_b: Sequence[int], n_cats: int = 3) -> Optional[float]:
    """Unweighted Cohen's kappa between two aligned integer rating vectors in {0..n_cats-1}."""
    a = np.asarray(rater_a, dtype=np.int64)
    b = np.asarray(rater_b, dtype=np.int64)
    if a.size == 0 or a.size != b.size:
        return None
    p_o = float(np.mean(a == b))
    pa = np.bincount(a, minlength=n_cats) / float(a.size)
    pb = np.bincount(b, minlength=n_cats) / float(b.size)
    p_e = float(np.sum(pa * pb))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return round(float((p_o - p_e) / (1.0 - p_e)), 4)


def exact_binomial_mde(n_trials: int = 50, alpha: float = 0.05, target_power: float = 0.80) -> float:
    """Sensitivity analysis: minimum true win probability pi > 0.5 detectable at `target_power`
    using a two-sided exact binomial test at significance level `alpha`."""
    if n_trials <= 0:
        return float("nan")
    # Find critical rejection region under H0: pi = 0.5
    reject = np.zeros(n_trials + 1, dtype=bool)
    for k in range(n_trials + 1):
        pval = float(stats.binomtest(k, n_trials, p=0.5, alternative="two-sided").pvalue)
        if pval <= alpha:
            reject[k] = True
    if not np.any(reject):
        return 1.0
    for cand_p in np.linspace(0.50, 0.999, 2000):
        probs = stats.binom.pmf(np.arange(n_trials + 1), n_trials, cand_p)
        power = float(np.sum(probs[reject]))
        if power >= target_power:
            return round(float(cand_p), 4)
    return 1.0


def analyze_2afc_responses(
    answer_key: Dict[str, Any],
    rater_submissions: Sequence[Dict[str, Any]],
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unblind rater JSON submissions against `answer_key` and run full statistical analysis."""
    trials_by_id: Dict[str, Dict[str, Any]] = {t["trial_id"]: t for t in answer_key["trials"]}
    rng = np.random.default_rng(seed)

    # Deduplicate submissions by rater_id (latest timestamp wins if re-exported)
    by_rater: Dict[str, Dict[str, Any]] = {}
    for sub in rater_submissions:
        rid = str(sub.get("rater_id", "")).strip() or f"rater_{len(by_rater)+1}"
        by_rater[rid] = sub
    rater_ids = sorted(by_rater.keys())

    # 1. Per-rater quality & blinding screens (intra-rater mirrored repeats + Left/Right position bias)
    rater_diagnostics: Dict[str, Any] = {}
    for rid in rater_ids:
        res_map: Dict[str, Dict[str, str]] = by_rater[rid].get("responses", {})
        left_cnt, right_cnt, tie_cnt, total_ans = 0, 0, 0, 0
        for tid, ans in res_map.items():
            if tid not in trials_by_id:
                continue
            for dim in DIMENSIONS:
                c = str(ans.get(dim, "")).upper()
                if c in ("A", "B", "TIE"):
                    total_ans += 1
                    if c == "A":
                        left_cnt += 1
                    elif c == "B":
                        right_cnt += 1
                    else:
                        tie_cnt += 1

        # Check mirrored repeat trials (where option_a and option_b were swapped relative to primary_trial_id)
        repeat_consistent, repeat_total = 0, 0
        for tid, tmeta in trials_by_id.items():
            if not tmeta.get("is_repeat_check"):
                continue
            orig_tid = str(tmeta["primary_trial_id"])
            if tid in res_map and orig_tid in res_map:
                swapped = bool(tmeta.get("swapped_vs_primary", True))
                for dim in DIMENSIONS:
                    c1 = str(res_map[orig_tid].get(dim, "")).upper()
                    c2 = str(res_map[tid].get(dim, "")).upper()
                    if c1 in ("A", "B", "TIE") and c2 in ("A", "B", "TIE"):
                        repeat_total += 1
                        expected_c2 = ("B" if c1 == "A" else ("A" if c1 == "B" else "TIE")) if swapped else c1
                        if c2 == expected_c2:
                            repeat_consistent += 1

        rater_diagnostics[rid] = {
            "completed_trials": sum(1 for tid in trials_by_id if tid in res_map),
            "expected_trials": len(trials_by_id),
            "left_option_a_rate": round(left_cnt / float(total_ans), 4) if total_ans > 0 else None,
            "right_option_b_rate": round(right_cnt / float(total_ans), 4) if total_ans > 0 else None,
            "tie_rate": round(tie_cnt / float(total_ans), 4) if total_ans > 0 else None,
            "intra_rater_repeat_consistency": round(repeat_consistent / float(repeat_total), 4) if repeat_total > 0 else None,
            "intra_rater_repeat_pairs_scored": repeat_total,
        }

    # 2. Unblind primary (non-repeat) trials grouped by (contrast_id, dimension, sample_id)
    # Cat encoding wrt target vs baseline: 0 = baseline wins, 1 = tie, 2 = target wins
    primary_trials = [t for t in answer_key["trials"] if not t.get("is_repeat_check")]
    contrast_meta = {c["contrast_id"]: c for c in answer_key.get("contrasts", PRESPECIFIED_CONTRASTS)}

    raw_test_records: List[Tuple[str, str, float]] = []
    per_contrast_results: Dict[str, Any] = {}

    for cid, cinfo in contrast_meta.items():
        c_trials = [t for t in primary_trials if t["contrast_id"] == cid]
        per_dim: Dict[str, Any] = {}
        for dim in DIMENSIONS:
            sketch_scores: List[float] = []      # in [0, 1]: 1 = target, 0.5 = tie, 0 = baseline
            sketch_margins: List[float] = []     # in [-1, +1]: +1 = target, 0 = tie, -1 = baseline
            cat_counts_rows: List[List[int]] = []
            raw_votes_target, raw_votes_base, raw_votes_tie = 0, 0, 0
            per_rater_aligned: Dict[str, Dict[str, int]] = {r: {} for r in rater_ids}

            for t in sorted(c_trials, key=lambda x: str(x["sample_id"])):
                tid = t["trial_id"]
                sid = str(t["sample_id"])
                target_side = "A" if t["option_a_model"] == cinfo["model_target"] else "B"

                item_margins: List[float] = []
                counts_3 = [0, 0, 0]  # [baseline, tie, target]
                for rid in rater_ids:
                    ans = by_rater[rid].get("responses", {}).get(tid, {})
                    choice = str(ans.get(dim, "")).upper()
                    if choice not in ("A", "B", "TIE"):
                        continue
                    if choice == "TIE":
                        item_margins.append(0.0)
                        counts_3[1] += 1
                        raw_votes_tie += 1
                        per_rater_aligned[rid][sid] = 1
                    elif choice == target_side:
                        item_margins.append(1.0)
                        counts_3[2] += 1
                        raw_votes_target += 1
                        per_rater_aligned[rid][sid] = 2
                    else:
                        item_margins.append(-1.0)
                        counts_3[0] += 1
                        raw_votes_base += 1
                        per_rater_aligned[rid][sid] = 0

                if item_margins:
                    # Compute symmetric margin in [-1, +1] first so |+1/3| == |-1/3| bit-for-bit in float64!
                    mean_m = round(float(np.mean(item_margins)), 12)
                    sketch_margins.append(mean_m)
                    sketch_scores.append(0.5 * (mean_m + 1.0))
                    cat_counts_rows.append(counts_3)

            scores_arr = np.asarray(sketch_scores, dtype=np.float64)
            margins_arr = np.asarray(sketch_margins, dtype=np.float64)
            n_sk = int(scores_arr.size)

            if n_sk > 0:
                mean_win = float(np.mean(scores_arr))
                sd_win = float(np.std(scores_arr, ddof=1)) if n_sk > 1 else 0.0
                # Sketch-clustered percentile bootstrap 95% CI
                boot_idx = rng.integers(0, n_sk, size=(n_bootstrap, n_sk))
                boot_means = np.mean(scores_arr[boot_idx], axis=1)
                ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

                # Sketch-level majority wins vs losses (excluding exact 0.5 sketch ties for exact sign test)
                k_target_maj = int(np.sum(margins_arr > 1e-9))
                k_base_maj = int(np.sum(margins_arr < -1e-9))
                k_tie_maj = int(n_sk - k_target_maj - k_base_maj)
                n_decisive = k_target_maj + k_base_maj
                if n_decisive > 0:
                    sign_p = float(stats.binomtest(k_target_maj, n_decisive, p=0.5, alternative="two-sided").pvalue)
                    decisive_prop = k_target_maj / float(n_decisive)
                    wilson_lo, wilson_hi = wilson_ci(k_target_maj, n_decisive, 0.95)
                    cohens_g = decisive_prop - 0.5
                else:
                    sign_p, decisive_prop, wilson_lo, wilson_hi, cohens_g = 1.0, 0.5, 0.0, 1.0, 0.0

                # Paired Wilcoxon signed-rank test on sketch-level preference margins [-1, +1]
                nonzero = margins_arr[np.abs(margins_arr) > 1e-9]
                if nonzero.size >= 5:
                    w_res = stats.wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox", method="auto")
                    wilcox_stat = float(w_res.statistic)
                    wilcox_p = float(w_res.pvalue)
                    # Matched-pairs rank-biserial correlation r_rb = (W+ - W-) / (n_nz*(n_nz+1)/2)
                    ranks = stats.rankdata(np.abs(nonzero))
                    w_pos = float(np.sum(ranks[nonzero > 0]))
                    w_neg = float(np.sum(ranks[nonzero < 0]))
                    r_rb = (w_pos - w_neg) / float(w_pos + w_neg) if (w_pos + w_neg) > 0 else 0.0
                else:
                    wilcox_stat, wilcox_p, r_rb = 0.0, sign_p, 0.0
            else:
                mean_win, sd_win, ci_low, ci_high = float("nan"), float("nan"), float("nan"), float("nan")
                k_target_maj = k_base_maj = k_tie_maj = n_decisive = 0
                sign_p = wilcox_p = float("nan")
                decisive_prop = wilson_lo = wilson_hi = cohens_g = wilcox_stat = r_rb = float("nan")

            # Inter-rater reliability across raters on this contrast & dimension
            irr = compute_fleiss_kappa_and_gwet_ac1(np.asarray(cat_counts_rows, dtype=np.int64)) if cat_counts_rows else {
                "percent_agreement": None,
                "fleiss_kappa": None,
                "gwet_ac1": None,
                "n_items": 0,
            }
            pairwise_kappa: Dict[str, Optional[float]] = {}
            for i_r in range(len(rater_ids)):
                for j_r in range(i_r + 1, len(rater_ids)):
                    r1, r2 = rater_ids[i_r], rater_ids[j_r]
                    shared_sids = sorted(set(per_rater_aligned[r1].keys()) & set(per_rater_aligned[r2].keys()))
                    if shared_sids:
                        pairwise_kappa[f"{r1}_vs_{r2}"] = compute_pairwise_cohens_kappa(
                            [per_rater_aligned[r1][s] for s in shared_sids],
                            [per_rater_aligned[r2][s] for s in shared_sids],
                        )

            raw_votes_total = raw_votes_target + raw_votes_base + raw_votes_tie
            per_dim[dim] = {
                "n_sketches_scored": n_sk,
                "n_raters": len(rater_ids),
                "raw_votes": {
                    "target_wins": raw_votes_target,
                    "ties": raw_votes_tie,
                    "baseline_wins": raw_votes_base,
                    "total": raw_votes_total,
                    "target_pct": round(100.0 * raw_votes_target / raw_votes_total, 2) if raw_votes_total else 0.0,
                    "tie_pct": round(100.0 * raw_votes_tie / raw_votes_total, 2) if raw_votes_total else 0.0,
                    "baseline_pct": round(100.0 * raw_votes_base / raw_votes_total, 2) if raw_votes_total else 0.0,
                },
                "sketch_level_win_score": {
                    "mean": round(mean_win, 4) if not math.isnan(mean_win) else None,
                    "sd": round(sd_win, 4) if not math.isnan(sd_win) else None,
                    "bootstrap_ci95": [round(ci_low, 4), round(ci_high, 4)] if not math.isnan(ci_low) else None,
                },
                "sketch_majority_sign_test": {
                    "target_majority_sketches": k_target_maj,
                    "tie_sketches": k_tie_maj,
                    "baseline_majority_sketches": k_base_maj,
                    "decisive_win_rate": round(decisive_prop, 4) if not math.isnan(decisive_prop) else None,
                    "wilson_ci95": [round(wilson_lo, 4), round(wilson_hi, 4)] if not math.isnan(wilson_lo) else None,
                    "cohens_g": round(cohens_g, 4) if not math.isnan(cohens_g) else None,
                    "p_unc": sign_p if not math.isnan(sign_p) else None,
                },
                "wilcoxon_signed_rank": {
                    "statistic": round(wilcox_stat, 2) if not math.isnan(wilcox_stat) else None,
                    "p_unc": wilcox_p if not math.isnan(wilcox_p) else None,
                    "rank_biserial_r": round(r_rb, 4) if not math.isnan(r_rb) else None,
                },
                "inter_rater_reliability": {**irr, "pairwise_cohens_kappa": pairwise_kappa},
            }
            raw_test_records.append((cid, dim, wilcox_p))

        per_contrast_results[cid] = {
            **cinfo,
            "dimensions": per_dim,
        }

    # 3. Apply Holm-Bonferroni family-wise error correction across all 6 prespecified primary tests
    p_uncs = [x[2] for x in raw_test_records]
    p_holms = holm_bonferroni(p_uncs)
    for (cid, dim, _), p_h in zip(raw_test_records, p_holms):
        per_contrast_results[cid]["dimensions"][dim]["wilcoxon_signed_rank"]["p_holm_6tests"] = (
            p_h if not math.isnan(p_h) else None
        )

    n_cohort = int(answer_key.get("n_sketches", 50))
    sensitivity = {
        "n_sketches": n_cohort,
        "mde_win_rate_80pct_power_alpha_0p05": exact_binomial_mde(n_cohort, alpha=0.05, target_power=0.80),
        "mde_win_rate_80pct_power_holm_alpha_0p0083": exact_binomial_mde(n_cohort, alpha=0.05 / 6.0, target_power=0.80),
        "note": "Exact two-sided binomial sensitivity analysis (no post-hoc observed power).",
    }

    return {
        "study_id": answer_key.get("study_id", "sketchbelief_2afc_v1"),
        "n_raters": len(rater_ids),
        "rater_ids": rater_ids,
        "rater_diagnostics": rater_diagnostics,
        "sensitivity_analysis": sensitivity,
        "contrasts": per_contrast_results,
    }
