#!/usr/bin/env python3
"""Suite B: SEVA multi-sample distributional coverage (M=12 samples/sketch) & JSD vs human trials.

Compares matched-budget (M=12) sampling strategies on SEVA test sketches:
  - `Cov_M0`:    Generic prompt baseline (no semantic beliefs)
  - `Cov_Shuf`:  Shuffled belief weights (same entropy H, broken concept alignment)
  - `Cov_IID`:   Independent i.i.d. sampling z ~ b_phi(z | S_k)
  - `Cov_Strat`: Stratified inverse-CDF sampling from b_phi(z | S_k)

Each generated image is independently labeled by a distinct held-out zero-shot classifier
(`openai/clip-vit-base-patch32`, never shared with the `CLIP-L/14@336` belief model) over
the 128 THINGS concepts, and compared against SEVA's 12-rater empirical human distribution
via base-2 Jensen-Shannon divergence (JSD), Top-3 human-mode recall, and within-sketch diversity.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if os.path.isdir("/data/user_storage/ishaan/sketchbelief/hf_cache"):
    os.environ.setdefault("HF_HOME", "/data/user_storage/ishaan/sketchbelief/hf_cache")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from sketchbelief.data import preprocess_sketch, read_manifest
from sketchbelief.evaluation.metrics import compute_jensen_shannon_divergence, compute_within_sketch_diversity
from sketchbelief.models import ControlNetBaselineAdapter
from sketchbelief.utils import derive_sample_seed, set_deterministic_mode


def main() -> int:
    parser = argparse.ArgumentParser(description="SEVA M=12 distributional coverage & JSD benchmark.")
    parser.add_argument("--seva-root", type=Path, default=Path("data/seva"))
    parser.add_argument("--manifest", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/manifests_final/seva_eval/seva_test_cohort_200.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/runs_final/seva_coverage_m12"))
    parser.add_argument("--num-sketches", type=int, default=60, help="Stratified subset size (60 * 12 = 720 imgs/variant)")
    parser.add_argument("--m-seeds", type=int, default=12)
    parser.add_argument("--qual-only", action="store_true", help="Only render & save 2 high-ambiguity qualitative M=12 strips (Cov_M0 vs Cov_Strat)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_deterministic_mode(args.seed, device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    recs = read_manifest(args.manifest)[: args.num_sketches]
    # Collect full 128-concept list from SEVA human_response_dist keys
    import pandas as pd
    trials = pd.read_csv(args.seva_root / "raw_external" / "recognition_data" / "human_recog_df.csv", usecols=["concept"])
    concepts = sorted({str(c).strip().lower().replace("_", " ") for c in trials["concept"].dropna().unique()})
    c2i = {c: i for i, c in enumerate(concepts)}

    # Load distinct held-out labeler (CLIP-B/32)
    label_id = "openai/clip-vit-base-patch32"
    clip_m = CLIPModel.from_pretrained(label_id, local_files_only=True).to(device).eval()
    clip_p = CLIPProcessor.from_pretrained(label_id, local_files_only=True)
    with torch.inference_mode():
        inp_t = clip_p(text=[f"a realistic photograph of a {c}" for c in concepts], return_tensors="pt", padding=True, truncation=True).to(device)
        tf = clip_m.get_text_features(**inp_t)
        if not isinstance(tf, torch.Tensor):
            tf = tf.pooler_output
        txt_emb = F.normalize(tf.float(), p=2, dim=-1)  # [128, D]

    adapter = ControlNetBaselineAdapter(device=device, dtype="float16", scheduler_name="unipc", local_files_only=True)
    adapter._ensure_loaded()

    neg = "3d render, cgi, painting, illustration, cartoon, fantasy, surreal, oversaturated, neon, artstation, monochrome, lowres, bad anatomy, worst quality, low quality"
    gen_cfg = {
        "num_inference_steps": 20,
        "guidance_scale": 7.5,
        "controlnet_conditioning_scale": 0.65,
        "negative_prompt": neg,
        "resolution": 512,
    }

    from scripts.generate import _resolve_prompt_and_belief

    if args.qual_only:
        qual_dir = args.out_dir / "qual_examples"
        qual_dir.mkdir(parents=True, exist_ok=True)
        all_recs = read_manifest(args.manifest)
        # Pick 2 genuinely ambiguous sketches (4s or 8s budget) with >=2 strong human modes and calibrated top-3 alignment
        scored_cands = []
        for r in all_recs:
            hdist = r.metadata.get("human_response_dist", {})
            bdist = r.metadata.get("predicted_concept_probs") or r.metadata.get("predicted_object_probs", {})
            top_h = sorted(hdist.items(), key=lambda kv: -float(kv[1]))
            top_b = sorted(bdist.items(), key=lambda kv: -float(kv[1]))
            if len(top_h) >= 2 and float(top_h[0][1]) <= 0.65 and float(top_h[1][1]) >= 0.16:
                overlap = len({k for k, _ in top_h[:3]} & {k for k, _ in top_b[:4]})
                scored_cands.append((overlap, float(top_h[1][1]), r))
        scored_cands.sort(key=lambda x: (-x[0], -x[1]))
        chosen = [x[2] for x in scored_cands[:2]]
        qual_meta: List[Dict[str, Any]] = []
        for rec in chosen:
            sk_path = args.seva_root / rec.sketch_path
            prep_wob, _, _ = preprocess_sketch(sk_path, resolution=512, line_polarity="white_on_black", pad_mode="letterbox", source_polarity="auto")
            prep_bow, _, _ = preprocess_sketch(sk_path, resolution=512, line_polarity="black_on_white", pad_mode="letterbox", source_polarity="auto")
            sdir = qual_dir / rec.sample_id
            sdir.mkdir(parents=True, exist_ok=True)
            prep_bow.save(sdir / "sketch.png")
            rec_info: Dict[str, Any] = {
                "sample_id": rec.sample_id,
                "target_concept": rec.metadata.get("target_concept", ""),
                "budget": rec.metadata.get("window", rec.metadata.get("budget", "")),
                "human_response_dist": rec.metadata.get("human_response_dist", {}),
                "predicted_object_probs": dict(sorted((rec.metadata.get("predicted_concept_probs") or rec.metadata.get("predicted_object_probs", {})).items(), key=lambda kv: -float(kv[1]))[:6]),
                "variants": {},
            }
            for vname, regime, smode in [("Cov_M0", "generic_template", "sample"), ("Cov_Strat", "predicted_belief", "stratified")]:
                cfg_mock = {
                    "prompt_regime": regime,
                    "prompt_template": "a photo, natural lighting, realistic",
                    "fallback_prompt": "a photo, natural lighting, realistic",
                    "guidance": {"belief_sampling_mode": smode, "belief_temperature": 1.0, "belief_top_k": 8},
                }
                imgs: List[Image.Image] = []
                prompts_used: List[str] = []
                for s_idx in range(args.m_seeds):
                    s_seed = derive_sample_seed(args.seed, rec.sample_id, s_idx)
                    prompt, _ = _resolve_prompt_and_belief(rec, cfg_mock, s_seed, seed_idx=s_idx, seeds_per_sketch=args.m_seeds)
                    out = adapter.generate(sketch=prep_wob, prompt=prompt, seed=s_seed, config=gen_cfg)
                    out.image.save(sdir / f"{vname}_seed{s_idx:02d}.png")
                    imgs.append(out.image)
                    prompts_used.append(prompt)
                with torch.inference_mode():
                    inp_i = clip_p(images=imgs, return_tensors="pt").to(device)
                    imf = clip_m.get_image_features(**inp_i)
                    if not isinstance(imf, torch.Tensor):
                        imf = imf.pooler_output
                    imf = F.normalize(imf.float(), p=2, dim=-1)
                    preds = [concepts[int(p)] for p in (imf @ txt_emb.T).argmax(dim=-1).cpu().numpy()]
                p_gen = np.zeros(len(concepts), dtype=np.float64)
                for pc in preds:
                    p_gen[c2i[pc]] += 1.0 / float(args.m_seeds)
                p_hum = np.zeros(len(concepts), dtype=np.float64)
                for k_c, v_c in rec.metadata["human_response_dist"].items():
                    if k_c in c2i:
                        p_hum[c2i[k_c]] = float(v_c)
                if p_hum.sum() > 0:
                    p_hum /= p_hum.sum()
                jsd_v = float(compute_jensen_shannon_divergence(p_gen, p_hum, normalize_log2=True).value or 0.0)
                rec_info["variants"][vname] = {"prompts": prompts_used, "predicted_labels": preds, "jsd": round(jsd_v, 4)}
            qual_meta.append(rec_info)
        (qual_dir / "qual_metadata.json").write_text(json.dumps(qual_meta, indent=2), encoding="utf-8")
        print(f"Saved {len(qual_meta)} qualitative SEVA M={args.m_seeds} examples to {qual_dir}", flush=True)
        return 0

    variants = [
        ("Cov_M0", "generic_template", "sample"),
        ("Cov_Shuf", "predicted_belief", "shuffle_weights"),
        ("Cov_IID", "predicted_belief", "sample"),
        ("Cov_Strat", "predicted_belief", "stratified"),
    ]

    summary: Dict[str, Any] = {"num_sketches": len(recs), "m_seeds": args.m_seeds, "labeler": label_id, "variants": {}}

    for vname, regime, smode in variants:
        t0 = time.monotonic()
        vdir = args.out_dir / vname
        vdir.mkdir(parents=True, exist_ok=True)
        jsds, recalls_top3, divs = [], [], []

        for r_idx, rec in enumerate(recs):
            sk_path = args.seva_root / rec.sketch_path
            prep_img, _, _ = preprocess_sketch(sk_path, resolution=512, line_polarity="white_on_black", pad_mode="letterbox", source_polarity="auto")
            cfg_mock = {
                "prompt_regime": regime,
                "prompt_template": "a photo, natural lighting, realistic",
                "fallback_prompt": "a photo, natural lighting, realistic",
                "guidance": {"belief_sampling_mode": smode, "belief_temperature": 1.0, "belief_top_k": 8},
            }

            imgs: List[Image.Image] = []
            for s_idx in range(args.m_seeds):
                s_seed = derive_sample_seed(args.seed, rec.sample_id, s_idx)
                prompt, _ = _resolve_prompt_and_belief(rec, cfg_mock, s_seed, seed_idx=s_idx, seeds_per_sketch=args.m_seeds)
                out = adapter.generate(sketch=prep_img, prompt=prompt, seed=s_seed, config=gen_cfg)
                imgs.append(out.image)

            # Classify M generated images independently with held-out CLIP-B/32
            with torch.inference_mode():
                inp_i = clip_p(images=imgs, return_tensors="pt").to(device)
                imf = clip_m.get_image_features(**inp_i)
                if not isinstance(imf, torch.Tensor):
                    imf = imf.pooler_output
                imf = F.normalize(imf.float(), p=2, dim=-1)
                preds = (imf @ txt_emb.T).argmax(dim=-1).cpu().numpy()

            p_gen = np.zeros(len(concepts), dtype=np.float64)
            for pidx in preds:
                p_gen[int(pidx)] += 1.0
            p_gen /= float(args.m_seeds)

            p_hum = np.zeros(len(concepts), dtype=np.float64)
            for k_c, v_c in rec.metadata["human_response_dist"].items():
                if k_c in c2i:
                    p_hum[c2i[k_c]] = float(v_c)
            if p_hum.sum() > 0:
                p_hum /= p_hum.sum()

            jsds.append(float(compute_jensen_shannon_divergence(p_gen, p_hum, normalize_log2=True).value or 0.0))
            top3_hum = set(np.argsort(-p_hum)[:3].tolist())
            recalls_top3.append(len(top3_hum & set(preds.tolist())) / float(min(3, len(top3_hum))))
            divs.append(float(compute_within_sketch_diversity(imf.cpu().numpy()).value or 0.0))

            if (r_idx + 1) % 20 == 0 or (r_idx + 1) == len(recs):
                print(f"  [{vname}] {r_idx+1}/{len(recs)} | mean_JSD={np.mean(jsds):.4f} top3_rec={np.mean(recalls_top3):.3f} div={np.mean(divs):.3f}", flush=True)

        summary["variants"][vname] = {
            "jsd_mean": round(float(np.mean(jsds)), 4),
            "jsd_std": round(float(np.std(jsds, ddof=1)), 4),
            "top3_human_mode_recall": round(float(np.mean(recalls_top3)), 4),
            "within_sketch_diversity": round(float(np.mean(divs)), 4),
            "elapsed_s": round(time.monotonic() - t0, 1),
        }

    out_json = args.out_dir / "seva_coverage_m12_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
