#!/usr/bin/env python3
"""Score blinded 2AFC human preference submissions and generate LaTeX/Markdown tables + Fig 6."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sketchbelief.evaluation.human_eval import DIMENSIONS, analyze_2afc_responses

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 0.001:
        return "< .001"
    return f"= {p:.3f}"


def plot_2afc_figure(summary: Dict[str, Any], out_pdf: Path, out_png: Path) -> None:
    cids = list(summary["contrasts"].keys())
    display = {
        "S3 (Ours) vs. M0": "S3 vs generic",
        "G4_full vs. G0_match": "Full gate vs constant",
        "X_S3 (SDXL) vs. S3 (SD1.5)": "SDXL + S3 vs SD1.5",
    }
    short_labels = [display.get(summary["contrasts"][c]["short_label"], summary["contrasts"][c]["short_label"]) for c in cids]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.3))
    dim_titles = {
        "photorealism": "A. Visual Photorealism Preference",
        "faithfulness": "B. Sketch Faithfulness Preference",
    }

    for ax, dim in zip(axes, DIMENSIONS):
        y = np.arange(len(cids))
        tgt_pcts, tie_pcts, base_pcts = [], [], []
        win_means, ci_los, ci_his, p_holms = [], [], [], []
        for cid in cids:
            d = summary["contrasts"][cid]["dimensions"][dim]
            rv = d["raw_votes"]
            tgt_pcts.append(rv["target_pct"])
            tie_pcts.append(rv["tie_pct"])
            base_pcts.append(rv["baseline_pct"])
            sw = d["sketch_level_win_score"]
            m_pct = 100.0 * float(sw["mean"] if sw["mean"] is not None else 0.5)
            lo_pct = 100.0 * float(sw["bootstrap_ci95"][0]) if sw["bootstrap_ci95"] else m_pct
            hi_pct = 100.0 * float(sw["bootstrap_ci95"][1]) if sw["bootstrap_ci95"] else m_pct
            win_means.append(m_pct)
            ci_los.append(max(0.0, m_pct - lo_pct))
            ci_his.append(max(0.0, hi_pct - m_pct))
            p_holms.append(d["wilcoxon_signed_rank"].get("p_holm_6tests"))

        ax.barh(y, tgt_pcts, height=0.52, color="#E76F51", edgecolor="white", label="Target Preferred")
        ax.barh(y, tie_pcts, left=tgt_pcts, height=0.52, color="#CBD5E1", edgecolor="white", label="Tie")
        ax.barh(
            y,
            base_pcts,
            left=np.array(tgt_pcts) + np.array(tie_pcts),
            height=0.52,
            color="#264653",
            edgecolor="white",
            label="Baseline Preferred",
        )
        ax.errorbar(
            win_means,
            y,
            xerr=[ci_los, ci_his],
            fmt="D",
            color="#111827",
            markersize=4.5,
            capsize=3,
            elinewidth=1.2,
            zorder=5,
            label="Mean Score (95% CI)",
        )
        ax.axvline(50.0, color="#111827", linestyle="--", linewidth=1.1, alpha=0.8, zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels(short_labels if dim == "photorealism" else [""] * len(cids), fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of Blinded 2AFC Judgments (%)")
        ax.set_title(dim_titles[dim])
        ax.grid(axis="x", alpha=0.2)

        for yi, m_v, p_h in zip(y, win_means, p_holms):
            sig = "***" if (p_h is not None and p_h < 0.001) else ("**" if (p_h is not None and p_h < 0.01) else ("*" if (p_h is not None and p_h < 0.05) else "ns"))
            ax.text(101.5, yi, f"{m_v:.1f}% ({sig})", va="center", ha="left", fontsize=8.0, clip_on=False)

    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.22), ncol=4)
    plt.subplots_adjust(wspace=0.22)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def write_tables_and_apa(summary: Dict[str, Any], out_md: Path, out_tex: Path) -> str:
    md = [
        f"# Blinded 2AFC Human Preference Results (N={summary['sensitivity_analysis']['n_sketches']} Sketches, R={summary['n_raters']} Raters)",
        "",
        "| Contrast (Target vs. Baseline) | Dimension | Target / Tie / Base (%) | Sketch Win Score [95% CI] | Wilcoxon r_rb | p_unc | p_Holm | Gwet AC1 / Fleiss κ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    tex = [
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Contrast & Dimension & Win / Tie / Loss (\\%) & Win Score [95\\% CI] & $r_{\\text{rb}}$ & $p_{\\text{unc}}$ & $p_{\\text{Holm}}$ & $AC_1$ / $\\kappa$ \\\\",
        "\\midrule",
    ]
    apa_lines: List[str] = []

    for cid, cdata in summary["contrasts"].items():
        short_lbl = cdata["short_label"]
        tex_lbl = short_lbl.replace("_", "\\_")
        for dim in DIMENSIONS:
            d = cdata["dimensions"][dim]
            rv = d["raw_votes"]
            sw = d["sketch_level_win_score"]
            wx = d["wilcoxon_signed_rank"]
            irr = d["inter_rater_reliability"]

            wtl = f"{rv['target_pct']:.1f} / {rv['tie_pct']:.1f} / {rv['baseline_pct']:.1f}"
            ci_s = f"{sw['mean']:.3f} [{sw['bootstrap_ci95'][0]:.3f}, {sw['bootstrap_ci95'][1]:.3f}]" if sw["mean"] is not None else "—"
            r_s = f"{wx['rank_biserial_r']:+.3f}" if wx["rank_biserial_r"] is not None else "—"
            pu_s = _fmt_p(wx.get("p_unc"))
            ph_s = _fmt_p(wx.get("p_holm_6tests"))
            irr_s = (
                f"{irr['gwet_ac1']:.2f} / {irr['fleiss_kappa']:.2f}"
                if irr.get("gwet_ac1") is not None and irr.get("fleiss_kappa") is not None
                else "—"
            )
            md.append(f"| {short_lbl} | {dim.capitalize()} | {wtl} | {ci_s} | {r_s} | {pu_s} | {ph_s} | {irr_s} |")
            tex.append(
                f"{tex_lbl} & {dim.capitalize()} & {wtl} & {ci_s} & {r_s} & ${pu_s}$ & ${ph_s}$ & {irr_s} \\\\"
            )
            if sw["mean"] is not None:
                irr_clause = (
                    f"inter-rater agreement = {100.0 * float(irr['percent_agreement']):.1f}%, "
                    f"Gwet's $AC_1 = {irr['gwet_ac1']:.2f}$, Fleiss' $\\kappa = {irr['fleiss_kappa']:.2f}$"
                    if irr.get("gwet_ac1") is not None and irr.get("fleiss_kappa") is not None
                    else f"single-rater ($R={summary['n_raters']}$; inter-rater $\\kappa$ populates at $R \\ge 2$)"
                )
                apa_lines.append(
                    f"- **{short_lbl} ({dim})**: Target achieved a sketch-clustered win score of "
                    f"$M = {sw['mean']:.3f}$ ($SD = {sw['sd']:.3f}$, 95% bootstrap CI $[{sw['bootstrap_ci95'][0]:.3f}, {sw['bootstrap_ci95'][1]:.3f}]$; "
                    f"Wilcoxon $W = {wx['statistic']:.1f}$, unadjusted $p {pu_s}$, Holm-adjusted $p {ph_s}$, $r_{{\\mathrm{{rb}}}} = {wx['rank_biserial_r']:+.2f}$; "
                    f"{irr_clause})."
                )

    tex.extend(["\\bottomrule", "\\end{tabular}"])
    md.extend(["", "## Rater Quality & Blinding Diagnostics", ""])
    for rid, rdiag in summary["rater_diagnostics"].items():
        md.append(
            f"- **{rid}**: {rdiag['completed_trials']}/{rdiag['expected_trials']} trials | "
            f"Left(A)={100.0*(rdiag['left_option_a_rate'] or 0):.1f}%, Right(B)={100.0*(rdiag['right_option_b_rate'] or 0):.1f}%, Tie={100.0*(rdiag['tie_rate'] or 0):.1f}% | "
            f"Mirrored repeat consistency = {100.0*(rdiag['intra_rater_repeat_consistency'] or 0):.1f}% ({rdiag['intra_rater_repeat_pairs_scored']} checks)"
        )
    sens = summary["sensitivity_analysis"]
    md.extend(
        [
            "",
            "## Sensitivity Analysis & APA Summary",
            f"- Minimum detectable decisive win rate at 80% power ($N={sens['n_sketches']}$, two-sided exact binomial): "
            f"$\\pi \\ge {sens['mde_win_rate_80pct_power_alpha_0p05']:.3f}$ ($\\alpha=.05$) / "
            f"$\\pi \\ge {sens['mde_win_rate_80pct_power_holm_alpha_0p0083']:.3f}$ (Holm-adjusted $\\alpha/6$).",
            "",
            *apa_lines,
        ]
    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    out_tex.write_text("\n".join(tex) + "\n", encoding="utf-8")
    return "\n".join(apa_lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze blinded 2AFC human preference JSON responses.")
    parser.add_argument("--root", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/human_eval_2afc"))
    parser.add_argument("--responses-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=Path("results/human_eval/final_human_eval_2afc.md"))
    parser.add_argument("--out-tex", type=Path, default=Path("results/human_eval/final_human_eval_2afc.tex"))
    parser.add_argument("--out-fig-pdf", type=Path, default=Path("results/human_eval/final_fig6_human_eval_2afc.pdf"))
    parser.add_argument("--out-fig-png", type=Path, default=Path("results/human_eval/final_fig6_human_eval_2afc.png"))
    args = parser.parse_args()

    key_path = args.root / "answer_key_SECRET.json"
    resp_dir = args.responses_dir or (args.root / "responses")
    if not key_path.exists():
        raise FileNotFoundError(f"Answer key not found: {key_path}")

    resp_files = sorted(resp_dir.glob("*.json"))
    if not resp_files:
        print(f"No rater response JSON files found yet in {resp_dir}.", flush=True)
        print("Once raters export `{rater_id}_2afc_responses.json` into that folder, re-run this script!", flush=True)
        return 2

    answer_key = json.loads(key_path.read_text(encoding="utf-8"))
    submissions = [json.loads(p.read_text(encoding="utf-8")) for p in resp_files]
    summary = analyze_2afc_responses(answer_key, submissions)

    out_json = args.out_json or (args.root / "human_eval_summary.json")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    apa_text = write_tables_and_apa(summary, args.out_md, args.out_tex)
    plot_2afc_figure(summary, args.out_fig_pdf, args.out_fig_png)

    print(f"Scored {len(submissions)} rater submission(s): {', '.join(summary['rater_ids'])}")
    print(apa_text)
    print(f"Saved summary JSON: {out_json}")
    print(f"Saved tables: {args.out_md}, {args.out_tex}")
    print(f"Saved figure: {args.out_fig_pdf}, {args.out_fig_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
