"""Unit tests for the blinded 2AFC human evaluation builder, unblinding, and statistical suite."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_human_eval_2afc import plot_2afc_figure, write_tables_and_apa
from sketchbelief.evaluation.human_eval import (
    PRESPECIFIED_CONTRASTS,
    analyze_2afc_responses,
    compute_fleiss_kappa_and_gwet_ac1,
    compute_pairwise_cohens_kappa,
    exact_binomial_mde,
    holm_bonferroni,
    select_stratified_sketch_cohort,
    wilson_ci,
)


@dataclass
class _MockRec:
    sample_id: str
    author_id: str


def test_stratified_cohort_balances_authors() -> None:
    recs = [_MockRec(sample_id=f"{a}_{i:04d}", author_id=str(a)) for a in (10, 20, 30, 40, 50) for i in range(12)]
    c1 = select_stratified_sketch_cohort(recs, n_sketches=25, seed=42)
    c2 = select_stratified_sketch_cohort(recs, n_sketches=25, seed=42)
    assert [r.sample_id for r in c1] == [r.sample_id for r in c2]
    counts = {a: sum(1 for r in c1 if r.author_id == str(a)) for a in (10, 20, 30, 40, 50)}
    assert counts == {10: 5, 20: 5, 30: 5, 40: 5, 50: 5}


def test_holm_wilson_irr_and_mde_math() -> None:
    adj = holm_bonferroni([0.04, 0.002, 0.015])
    # Sorted: 0.002*3=0.006, 0.015*2=0.030, 0.04*1=0.040
    assert np.allclose(adj, [0.040, 0.006, 0.030])

    lo, hi = wilson_ci(40, 50, confidence=0.95)
    assert 0.66 < lo < 0.80 < hi < 0.90

    mde = exact_binomial_mde(n_trials=50, alpha=0.05, target_power=0.80)
    assert 0.68 <= mde <= 0.72

    # High-prevalence agreement matrix (28 items unanimous cat 2, 2 items unanimous cat 0)
    mat = np.array([[0, 0, 3]] * 28 + [[3, 0, 0]] * 2, dtype=np.int64)
    irr = compute_fleiss_kappa_and_gwet_ac1(mat)
    assert irr["percent_agreement"] == 1.0
    assert irr["fleiss_kappa"] == 1.0
    assert irr["gwet_ac1"] == 1.0

    k12 = compute_pairwise_cohens_kappa([2, 2, 0, 1, 2], [2, 2, 0, 1, 2], n_cats=3)
    assert k12 == 1.0


def test_three_rater_symmetric_margin_tie_ranking() -> None:
    """Regression test: 3 raters voting (+1, 0, 0) vs (-1, 0, 0) must have identical |margin| = 1/3."""
    cinfo = PRESPECIFIED_CONTRASTS[0]
    trials = [
        {
            "trial_id": f"T{i+1:03d}",
            "contrast_id": cinfo["contrast_id"],
            "sample_id": f"sk_{i:02d}",
            "author_id": "12",
            "option_a_model": cinfo["model_target"],
            "option_b_model": cinfo["model_baseline"],
            "is_repeat_check": False,
            "primary_trial_id": None,
            "swapped_vs_primary": False,
        }
        for i in range(10)
    ]
    ak = {"study_id": "sym_test", "n_sketches": 10, "contrasts": [cinfo], "trials": trials}
    # 5 sketches with [A, TIE, TIE] (+1/3) and 5 sketches with [B, TIE, TIE] (-1/3) -> exact r_rb = 0.0, p = 1.0
    r1 = {f"T{i+1:03d}": {"photorealism": "A" if i < 5 else "B", "faithfulness": "TIE"} for i in range(10)}
    r2 = {f"T{i+1:03d}": {"photorealism": "TIE", "faithfulness": "TIE"} for i in range(10)}
    r3 = {f"T{i+1:03d}": {"photorealism": "TIE", "faithfulness": "TIE"} for i in range(10)}
    res = analyze_2afc_responses(ak, [{"rater_id": "r1", "responses": r1}, {"rater_id": "r2", "responses": r2}, {"rater_id": "r3", "responses": r3}])
    wx = res["contrasts"][cinfo["contrast_id"]]["dimensions"]["photorealism"]["wilcoxon_signed_rank"]
    assert wx["rank_biserial_r"] == 0.0
    assert abs(wx["p_unc"] - 1.0) < 1e-9


def test_end_to_end_unblinding_repeats_and_report_export(tmp_path: Path) -> None:
    trials: List[Dict[str, Any]] = []
    tid_counter = 1
    for cinfo in PRESPECIFIED_CONTRASTS:
        cid = cinfo["contrast_id"]
        m_tgt = cinfo["model_target"]
        m_base = cinfo["model_baseline"]
        for s_i in range(20):
            tgt_left = (s_i % 2 == 0)
            pt_id = f"T{tid_counter:03d}"
            tid_counter += 1
            trials.append(
                {
                    "trial_id": pt_id,
                    "contrast_id": cid,
                    "sample_id": f"sk_{s_i:02d}",
                    "author_id": "12",
                    "option_a_model": m_tgt if tgt_left else m_base,
                    "option_b_model": m_base if tgt_left else m_tgt,
                    "is_repeat_check": False,
                    "primary_trial_id": None,
                    "swapped_vs_primary": False,
                }
            )
            if s_i == 0:
                rep_id = f"T{tid_counter:03d}"
                tid_counter += 1
                trials.append(
                    {
                        "trial_id": rep_id,
                        "contrast_id": cid,
                        "sample_id": f"sk_{s_i:02d}",
                        "author_id": "12",
                        "option_a_model": m_base if tgt_left else m_tgt,
                        "option_b_model": m_tgt if tgt_left else m_base,
                        "is_repeat_check": True,
                        "primary_trial_id": pt_id,
                        "swapped_vs_primary": True,
                    }
                )

    answer_key = {
        "study_id": "unit_test_2afc",
        "n_sketches": 20,
        "contrasts": PRESPECIFIED_CONTRASTS,
        "trials": trials,
    }

    # Build 3 synthetic raters:
    # - r1 & r2 consistently prefer target on C1 (18/20), tie/split on C2, and stay 100% consistent on swapped repeats
    # - r3 clicks "A" blindly on everything (0% swapped repeat consistency, 100% Left bias)
    submissions = []
    for rid in ("r1", "r2"):
        resp: Dict[str, Dict[str, str]] = {}
        for t in trials:
            cid = t["contrast_id"]
            c_tgt = next(c["model_target"] for c in PRESPECIFIED_CONTRASTS if c["contrast_id"] == cid)
            tgt_side = "A" if t["option_a_model"] == c_tgt else "B"
            base_side = "B" if tgt_side == "A" else "A"
            sk_num = int(t["sample_id"].split("_")[1])
            if cid == "C1_M0_vs_S3":
                pick = tgt_side if sk_num < 18 else base_side
            else:
                pick = tgt_side if sk_num < 10 else base_side
            resp[t["trial_id"]] = {"photorealism": pick, "faithfulness": pick}
        submissions.append({"rater_id": rid, "responses": resp})

    blind_left = {t["trial_id"]: {"photorealism": "A", "faithfulness": "A"} for t in trials}
    submissions.append({"rater_id": "r3_left_biased", "responses": blind_left})

    summary = analyze_2afc_responses(answer_key, submissions, n_bootstrap=1000, seed=7)
    assert summary["rater_diagnostics"]["r1"]["intra_rater_repeat_consistency"] == 1.0
    assert summary["rater_diagnostics"]["r3_left_biased"]["intra_rater_repeat_consistency"] == 0.0
    assert summary["rater_diagnostics"]["r3_left_biased"]["left_option_a_rate"] == 1.0

    c1_photo = summary["contrasts"]["C1_M0_vs_S3"]["dimensions"]["photorealism"]
    assert c1_photo["sketch_level_win_score"]["mean"] > 0.70
    assert c1_photo["wilcoxon_signed_rank"]["p_unc"] < 0.005
    assert c1_photo["wilcoxon_signed_rank"]["p_holm_6tests"] < 0.02

    c2_photo = summary["contrasts"]["C2_G0_vs_G4"]["dimensions"]["photorealism"]
    assert abs(c2_photo["sketch_level_win_score"]["mean"] - 0.50) < 0.05

    md_out = tmp_path / "tab.md"
    tex_out = tmp_path / "tab.tex"
    pdf_out = tmp_path / "fig.pdf"
    png_out = tmp_path / "fig.png"
    apa = write_tables_and_apa(summary, md_out, tex_out)
    plot_2afc_figure(summary, pdf_out, png_out)
    assert "S3 (Ours) vs. M0" in apa
    assert md_out.exists() and tex_out.exists() and pdf_out.exists() and png_out.exists()
