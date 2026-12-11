#!/usr/bin/env python3
"""SEVA human-uncertainty alignment & calibration benchmark (Suite B, Part 1).

Uses the 8,192 SEVA sketches with 12-18 item-level human recognition trials each
(`human_recog_df.csv`, 99,715 total trials) and per-sketch human entropy/accuracy
(`human_sketches_R_df.csv`) across 4/8/16/32s drawing time budgets.

Protocol:
  1. Strictly disjoint stratified split: 25% `seva_dev` (temperature calibration ONLY),
     75% `seva_test` (untouched evaluation).
  2. Builds empirical human response distribution p_human(z | S_k) over the 128 canonical
     THINGS concepts (+ '<other>' for off-vocabulary human responses) and compares against
     calibrated categorical beliefs b_phi(z | S_k) from CLIP-B/32 and CLIP-L/14@336.
  3. Reports Categorical NLL, Brier (vs. hard concept and vs. soft human distribution),
     10-bin ECE, JSD(b_phi || p_human), and Spearman rho(H(b_phi), H_human) stratified by
     drawing time budget (4s / 8s / 16s / 32s).
  4. Exports a stratified 200-sketch `seva_test` manifest (balanced across low/med/high
     human entropy & time budgets) for multi-sample M=12 distributional coverage runs.
"""

from __future__ import annotations

import argparse
import ast
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats
from transformers import CLIPModel, CLIPProcessor

from sketchbelief.data import ManifestRecord, preprocess_sketch, write_manifest
from sketchbelief.evaluation.metrics import (
    compute_brier_score,
    compute_categorical_nll,
    compute_ece,
    compute_jensen_shannon_divergence,
)
from sketchbelief.utils import set_deterministic_mode


def _parse_response(val: Any) -> str:
    s = str(val).strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            d = ast.literal_eval(s)
            if isinstance(d, dict) and d:
                s = str(next(iter(d.values())))
        except Exception:
            pass
    return " ".join(s.lower().replace("_", " ").split())


def _extract_sketch_id(filename_recog: str) -> str:
    stem = Path(str(filename_recog)).stem
    return stem.split("_")[-1]


def build_seva_human_table(
    seva_root: Path,
) -> Tuple[pd.DataFrame, List[str], Dict[str, np.ndarray]]:
    recog_dir = seva_root / "raw_external" / "recognition_data"
    png_dir = seva_root / "raw_external" / "seva_production_pngs" / "seva_production_pngs"

    trials = pd.read_csv(recog_dir / "human_recog_df.csv")
    r_df = pd.read_csv(recog_dir / "human_sketches_R_df.csv")
    human_r = r_df[r_df["model"] == "human"].copy()
    human_r["sketch_id"] = human_r["sketch_id"].astype(str)

    concepts = sorted({str(c).strip().lower().replace("_", " ") for c in trials["concept"].dropna().unique()})
    c2i = {c: i for i, c in enumerate(concepts)}
    n_c = len(concepts)

    # Aggregate empirical human responses per sketch_id over the 128 canonical concepts
    # (recording in-vocab count & full open-response entropy)
    trials["sketch_id"] = trials["filename_recog"].map(_extract_sketch_id)
    trials["clean_resp"] = trials["response"].map(_parse_response)
    trials["clean_concept"] = trials["concept"].astype(str).str.strip().str.lower().str.replace("_", " ", regex=False)

    grouped_dist: Dict[str, np.ndarray] = {}
    rows: List[Dict[str, Any]] = []
    human_r_map = human_r.set_index("sketch_id").to_dict(orient="index")

    for sid, grp in trials.groupby("sketch_id", sort=True):
        png_path = png_dir / f"{sid}.png"
        if not png_path.exists():
            continue
        target_c = str(grp["clean_concept"].iloc[0])
        if target_c not in c2i:
            continue
        abstraction = int(round(float(grp["abstraction"].iloc[0])))
        n_trials = int(len(grp))

        # Build smoothed empirical distribution over 128 concepts for matching responses
        vec = np.zeros(n_c, dtype=np.float64)
        all_counts: Counter[str] = Counter()
        in_vocab = 0
        for resp in grp["clean_resp"]:
            all_counts[resp] += 1
            if resp in c2i:
                vec[c2i[resp]] += 1.0
                in_vocab += 1
        if in_vocab > 0:
            vec = vec / float(in_vocab)
        else:
            vec = np.full(n_c, 1.0 / n_c, dtype=np.float64)

        # Open-response Shannon entropy (nats) directly from trials + published human_sketches_R_df entropy
        p_open = np.array(list(all_counts.values()), dtype=np.float64) / float(n_trials)
        open_ent = float(-np.sum(p_open * np.log(np.clip(p_open, 1e-12, 1.0))))
        r_info = human_r_map.get(sid, {})
        pub_ent = float(r_info.get("entropy", open_ent))
        pub_acc = float(r_info.get("mean_top1_accuracy", float(np.mean(grp["clean_resp"] == target_c))))

        grouped_dist[sid] = vec
        rows.append(
            {
                "sketch_id": sid,
                "sketch_path": str(png_path.relative_to(seva_root)),
                "concept": target_c,
                "target_idx": c2i[target_c],
                "abstraction_s": abstraction,
                "n_trials": n_trials,
                "in_vocab_trials": in_vocab,
                "in_vocab_frac": in_vocab / float(n_trials),
                "human_open_entropy": open_ent,
                "human_pub_entropy": pub_ent,
                "human_top1_acc": pub_acc,
            }
        )

    df = pd.DataFrame(rows).sort_values("sketch_id").reset_index(drop=True)
    return df, concepts, grouped_dist


@torch.inference_mode()
def score_clip_zero_shot(
    df: pd.DataFrame,
    seva_root: Path,
    concepts: Sequence[str],
    model_id: str,
    device: str,
    batch_size: int = 128,
) -> np.ndarray:
    model = CLIPModel.from_pretrained(model_id, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
    res = int(getattr(model.config.vision_config, "image_size", 224))

    # Prompt ensemble (standard zero-shot sketch prompts, strictly concept-name only)
    templates = [
        "a simple line sketch of a {}",
        "a freehand drawing of a {}",
        "a black and white sketch of a {}",
    ]
    txt_embs = []
    for tmpl in templates:
        prompts = [tmpl.format(c) for c in concepts]
        inp = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        feat = model.get_text_features(**inp)
        if not isinstance(feat, torch.Tensor):
            feat = feat.pooler_output
        txt_embs.append(F.normalize(feat.float(), p=2, dim=-1))
    txt_emb = F.normalize(torch.stack(txt_embs, dim=0).mean(dim=0), p=2, dim=-1)  # [128, D]

    paths = [seva_root / p for p in df["sketch_path"].tolist()]

    def _load(p: Path) -> Image.Image:
        im, _, _ = preprocess_sketch(p, resolution=res, line_polarity="black_on_white", pad_mode="letterbox", source_polarity="auto")
        return im

    all_cos: List[np.ndarray] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for s in range(0, len(paths), batch_size):
            imgs = list(pool.map(_load, paths[s : s + batch_size]))
            inp = processor(images=imgs, return_tensors="pt").to(device)
            with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
                img_feat = model.get_image_features(**inp)
                if not isinstance(img_feat, torch.Tensor):
                    img_feat = img_feat.pooler_output
            img_feat = F.normalize(img_feat.float(), p=2, dim=-1)
            cos = (img_feat @ txt_emb.T).cpu().numpy()
            all_cos.append(cos)
    return np.concatenate(all_cos, axis=0)


def evaluate_seva_predictions(
    cos_logits: np.ndarray,
    df_split: pd.DataFrame,
    human_dists: Dict[str, np.ndarray],
    temperature: float,
) -> Tuple[Dict[str, Any], np.ndarray]:
    scaled = cos_logits / float(temperature)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs = probs / np.sum(probs, axis=1, keepdims=True)

    targets = df_split["target_idx"].to_numpy(dtype=np.int64)
    sids = df_split["sketch_id"].tolist()
    h_ent = df_split["human_pub_entropy"].to_numpy(dtype=np.float64)
    budgets = df_split["abstraction_s"].to_numpy(dtype=np.int64)
    in_vocab_frac = df_split["in_vocab_frac"].to_numpy(dtype=np.float64)

    nlls, brier_hard, brier_human, jsds, mod_ent, confs, accs = [], [], [], [], [], [], []
    for i, sid in enumerate(sids):
        p = probs[i]
        t = int(targets[i])
        yh = human_dists[sid]
        top1 = int(np.argmax(p))
        nlls.append(float(compute_categorical_nll(p, t).value or 0.0))
        brier_hard.append(float(compute_brier_score(p, t).value or 0.0))
        brier_human.append(float(compute_brier_score(p, yh).value or 0.0))
        jsds.append(float(compute_jensen_shannon_divergence(p, yh, normalize_log2=True).value or 0.0))
        mod_ent.append(float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0)))))
        confs.append(float(p[top1]))
        accs.append(1.0 if top1 == t else 0.0)

    mod_ent_arr = np.asarray(mod_ent, dtype=np.float64)
    jsds_arr = np.asarray(jsds, dtype=np.float64)
    valid_h = in_vocab_frac >= 0.5
    rho_all, p_all = stats.spearmanr(mod_ent_arr, h_ent)

    by_budget: Dict[str, Any] = {}
    for b in (4, 8, 16, 32):
        m = budgets == b
        if m.sum() == 0:
            continue
        rho_b, p_b = stats.spearmanr(mod_ent_arr[m], h_ent[m])
        by_budget[f"{b}s"] = {
            "n": int(m.sum()),
            "top1_acc": round(float(np.mean(np.asarray(accs)[m])), 4),
            "human_top1_acc": round(float(df_split["human_top1_acc"].to_numpy()[m].mean()), 4),
            "model_entropy_nats": round(float(mod_ent_arr[m].mean()), 4),
            "human_entropy_nats": round(float(h_ent[m].mean()), 4),
            "spearman_rho_entropy": round(float(rho_b), 4),
            "spearman_p": float(f"{p_b:.3e}"),
            "jsd_vs_human_all": round(float(jsds_arr[m].mean()), 4),
            "jsd_vs_human_invocab50": round(float(jsds_arr[m & valid_h].mean()), 4) if (m & valid_h).any() else None,
        }

    ece = float(compute_ece(confs, accs, n_bins=10).value or 0.0)
    summary = {
        "n": int(len(df_split)),
        "temperature": round(float(temperature), 5),
        "top1_acc": round(float(np.mean(accs)), 4),
        "categorical_nll_hard": round(float(np.mean(nlls)), 4),
        "brier_hard": round(float(np.mean(brier_hard)), 4),
        "brier_vs_human_dist": round(float(np.mean(brier_human)), 4),
        "ece_10bin": round(ece, 4),
        "jsd_vs_human_all": round(float(jsds_arr.mean()), 4),
        "jsd_vs_human_invocab50": round(float(jsds_arr[valid_h].mean()), 4) if valid_h.any() else None,
        "mean_model_entropy_nats": round(float(mod_ent_arr.mean()), 4),
        "mean_human_entropy_nats": round(float(h_ent.mean()), 4),
        "spearman_rho_entropy": round(float(rho_all), 4),
        "spearman_p": float(f"{p_all:.3e}"),
        "by_budget": by_budget,
    }
    return summary, probs


def main() -> int:
    parser = argparse.ArgumentParser(description="SEVA human-uncertainty alignment & calibration benchmark.")
    parser.add_argument("--seva-root", type=Path, default=Path("data/seva"))
    parser.add_argument("--out-dir", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/manifests_final/seva_eval"))
    parser.add_argument("--models", type=str, nargs="+", default=["openai/clip-vit-base-patch32", "openai/clip-vit-large-patch14-336"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cohort-size", type=int, default=200)
    args = parser.parse_args()

    set_deterministic_mode(args.seed, device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    t0 = time.monotonic()
    print("Parsing SEVA 99,715 human recognition trials...", flush=True)
    df, concepts, human_dists = build_seva_human_table(args.seva_root)
    print(f"Indexed {len(df)} human-annotated SEVA sketches across {len(concepts)} concepts", flush=True)

    # Disjoint stratified 25% dev (calibration) / 75% test (untouched evaluation)
    rng = np.random.default_rng(args.seed)
    dev_mask = np.zeros(len(df), dtype=bool)
    for (_, _), grp in df.groupby(["concept", "abstraction_s"], sort=True):
        idxs = grp.index.to_numpy().copy()
        rng.shuffle(idxs)
        n_dev = max(1, int(round(0.25 * len(idxs))))
        dev_mask[idxs[:n_dev]] = True

    df_dev = df[dev_mask].reset_index(drop=True)
    df_test = df[~dev_mask].reset_index(drop=True)
    print(f"Disjoint SEVA split: dev={len(df_dev)} (calibration), test={len(df_test)} (untouched)", flush=True)

    results: Dict[str, Any] = {
        "n_total": int(len(df)),
        "n_dev": int(len(df_dev)),
        "n_test": int(len(df_test)),
        "n_concepts": len(concepts),
        "seed": args.seed,
        "models": {},
    }

    best_model_probs_test: Optional[np.ndarray] = None
    best_model_id: str = args.models[-1]

    for mid in args.models:
        print(f"Scoring SEVA with {mid}...", flush=True)
        cos_dev = score_clip_zero_shot(df_dev, args.seva_root, concepts, mid, device=device)
        cos_test = score_clip_zero_shot(df_test, args.seva_root, concepts, mid, device=device)

        # Fit categorical temperature T* strictly on seva_dev via categorical NLL against hard concept
        # AND also record T_human fit against soft human response distribution on seva_dev!
        cos_dev_t = torch.from_numpy(cos_dev).float()
        tgt_dev_t = torch.from_numpy(df_dev["target_idx"].to_numpy(dtype=np.int64).copy())
        hum_dev_t = torch.from_numpy(np.stack([human_dists[sid] for sid in df_dev["sketch_id"]], axis=0)).float()

        best_t_hard, best_nll_h = 0.01, float("inf")
        best_t_hum, best_nll_hum = 0.01, float("inf")
        for cand_t in np.geomspace(0.003, 0.2, 250):
            lp = F.log_softmax(cos_dev_t / float(cand_t), dim=-1)
            nll_h = float(F.nll_loss(lp, tgt_dev_t).item())
            nll_hum = float(-(hum_dev_t * lp).sum(dim=-1).mean().item())
            if nll_h < best_nll_h:
                best_nll_h, best_t_hard = nll_h, float(cand_t)
            if nll_hum < best_nll_hum:
                best_nll_hum, best_t_hum = nll_hum, float(cand_t)

        # Uncalibrated baseline temperature = 0.01 (standard CLIP logit_scale=100)
        uncal_test, _ = evaluate_seva_predictions(cos_test, df_test, human_dists, temperature=0.01)
        cal_hard_test, probs_hard = evaluate_seva_predictions(cos_test, df_test, human_dists, temperature=best_t_hard)
        cal_hum_test, probs_hum = evaluate_seva_predictions(cos_test, df_test, human_dists, temperature=best_t_hum)
        cal_hard_dev, _ = evaluate_seva_predictions(cos_dev, df_dev, human_dists, temperature=best_t_hard)

        results["models"][mid] = {
            "dev_calibrated_hard": cal_hard_dev,
            "test_uncalibrated_clip_default": uncal_test,
            "test_calibrated_hard_nll": cal_hard_test,
            "test_calibrated_human_dist_nll": cal_hum_test,
        }
        if mid == best_model_id:
            best_model_probs_test = probs_hum

    # Export stratified 200-sketch SEVA test cohort (balanced across 4 time budgets & human entropy tertiles,
    # filtered to sketches with >= 50% in-vocab human responses so JSD over 128 concepts is clean!)
    assert best_model_probs_test is not None
    eligible = df_test[df_test["in_vocab_frac"] >= 0.5].copy()
    eligible["ent_bucket"] = pd.qcut(eligible["human_pub_entropy"], q=3, labels=["low", "medium", "high"])
    cohort_indices: List[int] = []
    per_cell = max(1, args.cohort_size // 12)
    for b in (4, 8, 16, 32):
        for eb in ("low", "medium", "high"):
            sub = eligible[(eligible["abstraction_s"] == b) & (eligible["ent_bucket"] == eb)].index.to_numpy().copy()
            rng.shuffle(sub)
            cohort_indices.extend(sub[:per_cell].tolist())
    # Top up to exact cohort_size if needed
    remaining = [idx for idx in eligible.index.tolist() if idx not in set(cohort_indices)]
    rng.shuffle(remaining)
    while len(cohort_indices) < min(args.cohort_size, len(eligible)) and remaining:
        cohort_indices.append(remaining.pop())
    cohort_indices = sorted(cohort_indices[: args.cohort_size])

    cohort_recs: List[ManifestRecord] = []
    for idx in cohort_indices:
        row = df_test.iloc[idx]
        sid = str(row["sketch_id"])
        p_mod = best_model_probs_test[idx]
        p_hum = human_dists[sid]
        top_mod_idx = np.argsort(-p_mod)[:10]
        top_mod = {concepts[j]: round(float(p_mod[j]), 6) for j in top_mod_idx if float(p_mod[j]) > 1e-6}
        hum_map = {concepts[j]: round(float(p_hum[j]), 6) for j in range(len(concepts)) if float(p_hum[j]) > 0.0}
        scene_hyps = {f"a realistic photograph of a {c}, natural lighting": p for c, p in top_mod.items()}
        cohort_recs.append(
            ManifestRecord(
                sample_id=sid,
                group_id=str(row["concept"]),
                author_id=None,
                dataset="seva",
                split="eval",
                sketch_path=str(row["sketch_path"]),
                stroke_path=None,
                image_path=None,
                captions=[str(row["concept"])],
                metadata={
                    "target_concept": str(row["concept"]),
                    "abstraction_s": int(row["abstraction_s"]),
                    "n_human_trials": int(row["n_trials"]),
                    "human_pub_entropy": round(float(row["human_pub_entropy"]), 4),
                    "human_top1_acc": round(float(row["human_top1_acc"]), 4),
                    "human_response_dist": hum_map,
                    "predicted_concept_probs": top_mod,
                    "predicted_scene_hypotheses": scene_hyps,
                    "belief_model_id": best_model_id,
                },
            )
        )

    cohort_path = args.out_dir / "seva_test_cohort_200.jsonl"
    write_manifest(cohort_recs, cohort_path)
    results["seva_test_cohort_200_path"] = str(cohort_path)
    results["elapsed_seconds"] = round(time.monotonic() - t0, 2)

    out_json = args.out_dir / "seva_belief_alignment_results.json"
    out_json.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
