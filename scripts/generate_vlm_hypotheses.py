#!/usr/bin/env python3
"""Complementary open-vocabulary scene hypothesis generator using Qwen2.5-VL-7B-Instruct.

Methodological safeguard:
  - Qwen2.5-VL-7B reads ONLY the freehand sketch image S_k (zero access to captions/photos)
    and proposes M=5 distinct, plausible, full-scene natural-language hypotheses (capturing
    multiple objects, counts, spatial layout, and wide/close framing).
  - We NEVER treat raw VLM text-stated confidences as calibrated probabilities.
  - Instead, every VLM candidate set Z_VLM(S_k) is scored and normalized by our held-out-calibrated
    CLIP-L/14@336 contrastive sketch-scene scorer (fit strictly on FS-COCO train, temperature T_cat
    calibrated strictly on FS-COCO dev).
  - Evaluates standalone hypothesis quality (GT-caption semantic similarity, categorical NLL, Brier,
    10-bin ECE, entropy) completely separately from downstream image generation.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, CLIPModel, CLIPProcessor, Qwen2_5_VLForConditionalGeneration

from sketchbelief.data import ManifestRecord, preprocess_sketch, read_manifest, write_manifest
from sketchbelief.evaluation.metrics import compute_brier_score, compute_categorical_nll, compute_ece
from sketchbelief.utils import append_compute_log, set_deterministic_mode


VLM_SYSTEM_PROMPT = (
    "You are an expert visual interpreter of rough, amateur freehand scene sketches. "
    "Given a black-and-white line sketch, propose exactly 5 distinct, realistic photographic scene "
    "descriptions that could plausibly match the drawn layout, object counts, positions, and scale "
    "(e.g., wide shot vs close-up). Do not mention 'sketch', 'drawing', or 'lines' in your descriptions. "
    "Return ONLY a JSON array of 5 concise strings (10-22 words each), ordered from most to least likely."
)


def _parse_vlm_hypotheses(raw_text: str, k: int = 5) -> List[str]:
    text = raw_text.strip()
    m = re.search(r"\[[\s\S]*\]", text)
    cands: List[str] = []
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                cands = [str(x).strip() for x in arr if isinstance(x, str) and len(str(x).strip()) >= 5]
        except Exception:
            pass
    if not cands:
        for line in text.splitlines():
            clean = re.sub(r"^\s*(?:[-*]|\d+[.):])\s*", "", line).strip().strip('"').strip("'")
            if len(clean.split()) >= 3 and not clean.lower().startswith(("here are", "sure", "based on")):
                cands.append(clean)

    out: List[str] = []
    seen: set[str] = set()
    for c in cands:
        c = re.sub(r"\b(freehand|line)?\s*(sketch|drawing)\s+of\b", "photo of", c, flags=re.I)
        c = " ".join(c.split()).rstrip(".")
        low = c.lower()
        if c and low not in seen:
            seen.add(low)
            out.append(c)
        if len(out) >= k:
            break
    while len(out) < k:
        out.append("a realistic natural outdoor scene, natural lighting")
    return out[:k]


def _to_photo_prompt(desc: str) -> str:
    d = " ".join(desc.strip().split()).rstrip(".")
    low = d.lower()
    if low.startswith(("a photo", "photo of", "a realistic photo", "wide shot photo", "a wide shot")):
        return f"{d}, natural lighting, realistic"
    return f"a realistic photograph of {d}, natural lighting"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Qwen2.5-VL scene hypotheses scored by calibrated CLIP-L/14@336.")
    parser.add_argument("--data-root", type=Path, default=Path("data/fs_coco"))
    parser.add_argument("--eval-manifest", type=Path, default=Path("artifacts/manifests/fscoco_eval_cohort.jsonl"))
    parser.add_argument("--dev-subset-manifest", type=Path, default=Path("artifacts/manifests/fscoco_dev.jsonl"))
    parser.add_argument("--dev-cal-size", type=int, default=200, help="Dev sketches used ONLY to calibrate T_vlm")
    parser.add_argument("--belief-ckpt", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/checkpoints/belief_v2/clip_l14_scene_belief_v2.pt"))
    parser.add_argument("--vlm-id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--out-dir", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/manifests_final"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-hypotheses", type=int, default=5)
    parser.add_argument("--compute-log", type=Path, default=Path("docs/compute_log.csv"))
    parser.add_argument("--no-compute-log", action="store_true")
    args = parser.parse_args()

    set_deterministic_mode(args.seed, device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    start_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()

    dev_recs = read_manifest(args.dev_subset_manifest)[: args.dev_cal_size]
    eval_recs = read_manifest(args.eval_manifest)

    cache_path = args.out_dir / "qwen25vl_raw_candidates_cache.json"
    cache: Dict[str, List[str]] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    all_recs = list(dev_recs) + list(eval_recs)
    missing = [r for r in all_recs if r.sample_id not in cache]
    if missing:
        print(f"Loading {args.vlm_id} to propose hypotheses for {len(missing)} sketches...", flush=True)
        vlm_proc = AutoProcessor.from_pretrained(args.vlm_id, local_files_only=True)
        vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.vlm_id,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to(device).eval()

        for idx, rec in enumerate(missing, 1):
            sk_path = Path(rec.sketch_path)
            if not sk_path.is_absolute():
                sk_path = (args.data_root / sk_path).resolve()
            sk_img, _, _ = preprocess_sketch(sk_path, resolution=384, line_polarity="black_on_white", pad_mode="letterbox", source_polarity="auto")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": sk_img},
                        {"type": "text", "text": VLM_SYSTEM_PROMPT},
                    ],
                }
            ]
            text_prompt = vlm_proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = vlm_proc(text=[text_prompt], images=[sk_img], padding=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                gen_ids = vlm.generate(**inputs, max_new_tokens=220, do_sample=False)
            trimmed = gen_ids[0][inputs["input_ids"].shape[1] :]
            raw_out = vlm_proc.decode(trimmed, skip_special_tokens=True)
            cache[rec.sample_id] = _parse_vlm_hypotheses(raw_out, k=args.num_hypotheses)
            if idx % 25 == 0 or idx == len(missing):
                cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
                print(f"  VLM proposed {idx}/{len(missing)} (latest: {cache[rec.sample_id][0][:70]})", flush=True)

        del vlm
        torch.cuda.empty_cache()
    else:
        print(f"All {len(all_recs)} VLM candidate sets loaded from cache {cache_path}", flush=True)

    ckpt = torch.load(args.belief_ckpt, map_location="cpu", weights_only=True)
    clip_id = str(ckpt["model_id"])
    img_res = int(ckpt.get("image_size", 336))
    clip_model = CLIPModel.from_pretrained(clip_id, local_files_only=True).to(device).eval()
    clip_model.load_state_dict({**clip_model.state_dict(), **{k: v.to(device) for k, v in ckpt["vision_state_dict"].items()}})
    clip_proc = CLIPProcessor.from_pretrained(clip_id, local_files_only=True)

    @torch.inference_mode()
    def _score_split(recs: Sequence[ManifestRecord]) -> Tuple[np.ndarray, np.ndarray, List[List[str]]]:
        cos_mat = np.zeros((len(recs), args.num_hypotheses), dtype=np.float32)
        gt_cos_mat = np.zeros((len(recs), args.num_hypotheses), dtype=np.float32)
        cands_all: List[List[str]] = []
        for i, rec in enumerate(recs):
            sk_path = Path(rec.sketch_path)
            if not sk_path.is_absolute():
                sk_path = (args.data_root / sk_path).resolve()
            sk_img, _, _ = preprocess_sketch(sk_path, resolution=img_res, line_polarity="black_on_white", pad_mode="letterbox", source_polarity="auto")
            cands = cache[rec.sample_id][: args.num_hypotheses]
            cands_all.append(cands)
            gt_cap = rec.captions[0] if rec.captions else "a natural scene"

            inp_img = clip_proc(images=[sk_img], return_tensors="pt").to(device)
            inp_txt = clip_proc(text=cands + [gt_cap], return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
                ie = clip_model.get_image_features(**inp_img)
                te = clip_model.get_text_features(**inp_txt)
                if not isinstance(ie, torch.Tensor):
                    ie = ie.pooler_output
                if not isinstance(te, torch.Tensor):
                    te = te.pooler_output
            ie = F.normalize(ie.float(), p=2, dim=-1)
            te = F.normalize(te.float(), p=2, dim=-1)
            cand_te = te[:-1]
            gt_te = te[-1:]
            cos_mat[i] = (ie @ cand_te.T).squeeze(0).cpu().numpy()
            gt_cos_mat[i] = (gt_te @ cand_te.T).squeeze(0).cpu().numpy()
        return cos_mat, gt_cos_mat, cands_all

    print("Scoring dev & eval VLM candidate pools with fine-tuned CLIP-L/14@336...", flush=True)
    dv_cos, dv_gt_cos, _ = _score_split(dev_recs)
    ev_cos, ev_gt_cos, ev_cands = _score_split(eval_recs)

    dv_tgt = torch.tensor(np.argmax(dv_gt_cos, axis=1), dtype=torch.long)
    dv_cos_t = torch.from_numpy(dv_cos).float()
    best_t_vlm, best_nll = 0.03, float("inf")
    for cand_t in np.geomspace(0.005, 0.5, 300):
        nll = float(F.cross_entropy(dv_cos_t / float(cand_t), dv_tgt).item())
        if nll < best_nll:
            best_nll, best_t_vlm = nll, float(cand_t)

    def _eval_vlm_pool(cos_m: np.ndarray, gt_m: np.ndarray, t_val: float) -> Tuple[Dict[str, float], np.ndarray]:
        logits = cos_m / t_val
        logits = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / probs.sum(axis=1, keepdims=True)

        nlls, briers, confs, accs, ents, top1_gt, best_gt, vlm_rank1_gt = [], [], [], [], [], [], [], []
        for i in range(cos_m.shape[0]):
            p = probs[i]
            tgt = int(np.argmax(gt_m[i]))
            top1 = int(np.argmax(p))
            nlls.append(float(compute_categorical_nll(p, tgt).value or 0.0))
            briers.append(float(compute_brier_score(p, tgt).value or 0.0))
            confs.append(float(p[top1]))
            accs.append(1.0 if top1 == tgt else 0.0)
            ents.append(float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))) / np.log(len(p))))
            top1_gt.append(float(gt_m[i, top1]))
            best_gt.append(float(np.max(gt_m[i])))
            vlm_rank1_gt.append(float(gt_m[i, 0]))
        ece = float(compute_ece(confs, accs, n_bins=10).value or 0.0)
        return {
            "categorical_nll": round(float(np.mean(nlls)), 4),
            "categorical_brier": round(float(np.mean(briers)), 4),
            "ece_10bin": round(ece, 4),
            "top1_choice_acc": round(float(np.mean(accs)), 4),
            "top1_calibrated_gt_caption_cos": round(float(np.mean(top1_gt)), 4),
            "vlm_first_choice_gt_caption_cos": round(float(np.mean(vlm_rank1_gt)), 4),
            "oracle_in_pool_gt_caption_cos": round(float(np.mean(best_gt)), 4),
            "mean_normalized_entropy": round(float(np.mean(ents)), 4),
        }, probs

    dv_stats, _ = _eval_vlm_pool(dv_cos, dv_gt_cos, best_t_vlm)
    ev_uncal, _ = _eval_vlm_pool(ev_cos, ev_gt_cos, t_val=1.0 / float(ckpt.get("logit_scale", 14.0)))
    ev_cal, ev_probs = _eval_vlm_pool(ev_cos, ev_gt_cos, t_val=best_t_vlm)

    s4_recs: List[ManifestRecord] = []
    for i, rec in enumerate(eval_recs):
        h_map = {_to_photo_prompt(c): round(float(p), 6) for c, p in zip(ev_cands[i], ev_probs[i])}
        meta = dict(rec.metadata)
        meta["predicted_scene_hypotheses"] = h_map
        meta["vlm_raw_candidates"] = ev_cands[i]
        meta["belief_model_id"] = "qwen25vl_pool_plus_calibrated_clip_l14"
        meta["temperature_cat_vlm"] = round(best_t_vlm, 4)
        s4_recs.append(
            ManifestRecord(
                sample_id=rec.sample_id,
                group_id=rec.group_id,
                author_id=rec.author_id,
                dataset=rec.dataset,
                split=rec.split,
                sketch_path=rec.sketch_path,
                stroke_path=rec.stroke_path,
                image_path=rec.image_path,
                captions=list(rec.captions),
                metadata=meta,
            )
        )

    s4_manifest = args.out_dir / "fscoco_eval_S4_qwen25vl_calibrated.jsonl"
    write_manifest(s4_recs, s4_manifest)

    elapsed_s = time.monotonic() - t0
    report = {
        "vlm_id": args.vlm_id,
        "scorer_ckpt": str(args.belief_ckpt),
        "dev_cal_size": len(dev_recs),
        "eval_size": len(eval_recs),
        "temperature_cat_vlm": round(best_t_vlm, 4),
        "dev_calibrated": dv_stats,
        "eval_uncalibrated": ev_uncal,
        "eval_calibrated": ev_cal,
        "s4_manifest": str(s4_manifest),
        "elapsed_seconds": round(elapsed_s, 2),
    }
    (args.out_dir / "S4_qwen25vl_hypothesis_metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    if not args.no_compute_log:
        end_utc = datetime.now(timezone.utc).isoformat()
        wall_h = elapsed_s / 3600.0
        uses_gpu = device.startswith("cuda")
        append_compute_log(
            log_path=args.compute_log,
            run_id="vlm_qwen25vl_hypotheses",
            start_utc=start_utc,
            end_utc=end_utc,
            device_type=torch.cuda.get_device_name(0) if uses_gpu else "CPU",
            device_count=1 if uses_gpu else 0,
            wall_hours=wall_h,
            gpu_hours=wall_h if uses_gpu else 0.0,
            rate_usd_per_gpu_hour=0.59 if uses_gpu else 0.0,
            notes=f"Qwen2.5-VL-7B proposals ({len(all_recs)} sketches) scored by calibrated CLIP-L/14@336, T_vlm={best_t_vlm:.4f}",
        )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
