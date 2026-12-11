#!/usr/bin/env python3
"""Test whether open-vocabulary Qwen helps where the training-caption bank is weak.

Two measurements, both caption similarity (not a new image run):

1. Confidence switch. On dev, choose a threshold on the S3 sketch-text score.
   At eval, keep the retrieved caption when that score is high and use the
   raw Qwen string when it is low. Also test whether a low score actually
   marks the sketches where Qwen is closer to the reference caption.

2. Out-of-bank nouns. Find eval sketches whose ground-truth caption uses a
   concept, or a content word, that never appears in the 6,017 training
   captions. Score S3 against raw Qwen there. Generate Qwen proposals only
   for those sketches when they are not already cached.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_HOME", "/data/user_storage/ishaan/sketchbelief/hf_cache")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from scripts.generate_vlm_hypotheses import VLM_SYSTEM_PROMPT, _parse_vlm_hypotheses
from scripts.train_scene_belief_v2 import (
    clean_caption_to_photo_prompt,
    extract_concepts,
    load_sketch_at_prefix,
    mmr_select_hypotheses,
)
from sketchbelief.data import ManifestRecord, read_manifest

STOP = {
    "the", "and", "with", "from", "into", "onto", "over", "under", "near", "next",
    "that", "this", "these", "those", "there", "here", "some", "several", "other",
    "another", "while", "are", "was", "were", "been", "being", "his", "her", "their",
    "its", "for", "not", "but", "has", "have", "had", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine", "ten", "few", "many", "very", "just",
    "also", "than", "then", "them", "they", "who", "what", "which", "where", "when",
    "a", "an", "of", "on", "in", "to", "by", "at", "is", "as", "or", "be", "it",
}


def _content_tokens(caption: str) -> List[str]:
    text = re.sub(r"[^a-z\s]", " ", caption.lower())
    return [tok for tok in text.split() if len(tok) >= 3 and tok not in STOP]


def _edit_distance(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _novel_nouns(caption: str, bank_tokens: set[str]) -> List[str]:
    """Content words absent from the bank that are not typos or modifiers of bank words."""
    found: List[str] = []
    for tok in _content_tokens(caption):
        if tok in bank_tokens or tok.endswith(("ing", "ed", "ly")) or len(tok) < 4:
            continue
        near = False
        for other in bank_tokens:
            if abs(len(other) - len(tok)) > 2:
                continue
            if _edit_distance(tok, other) <= 1:
                near = True
                break
        if not near and tok not in found:
            found.append(tok)
    return found


def _mean(xs: Sequence[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def _auc_low_score_predicts_positive(score: np.ndarray, positive: np.ndarray) -> float:
    """Probability a random positive has a lower score than a random negative."""
    pos = score[positive]
    neg = score[~positive]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Mann-Whitney, midrank ties.
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p < neg) + 0.5 * np.sum(p == neg))
    return float(wins / (pos.size * neg.size))


def _encode_images(model, proc, recs, data_root: Path, img_res: int, device: str) -> torch.Tensor:
    embs: List[torch.Tensor] = []
    for s in range(0, len(recs), 32):
        imgs = [load_sketch_at_prefix(r, data_root, resolution=img_res, prefix_fraction=1.0) for r in recs[s : s + 32]]
        pv = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device)
        with torch.inference_mode():
            out = model.get_image_features(pixel_values=pv)
            if not isinstance(out, torch.Tensor):
                out = out.pooler_output
        embs.append(F.normalize(out.float(), p=2, dim=-1).cpu())
    return torch.cat(embs, dim=0)


def _encode_texts(model, proc, texts: Sequence[str], device: str) -> torch.Tensor:
    if not texts:
        return torch.zeros((0, 1))
    inp = proc(text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
    with torch.inference_mode():
        te = model.get_text_features(**inp)
        if not isinstance(te, torch.Tensor):
            te = te.pooler_output
    return F.normalize(te.float(), p=2, dim=-1).cpu()


def _row_from_pools(
    sketch: torch.Tensor,
    s3_prompts: Sequence[str],
    s3_probs: Sequence[float],
    s4_raw: Sequence[str],
    gt: str,
    text_cache: Dict[str, torch.Tensor],
    model,
    proc,
    device: str,
) -> Dict[str, float | str | List[str]]:
    needed = [t for t in list(s3_prompts) + list(s4_raw) + [gt] if t not in text_cache]
    if needed:
        emb = _encode_texts(model, proc, needed, device)
        for text, vec in zip(needed, emb):
            text_cache[text] = vec
    s3_emb = torch.stack([text_cache[t] for t in s3_prompts])
    s4_emb = torch.stack([text_cache[t] for t in s4_raw])
    gt_emb = text_cache[gt]
    s3_sketch = (s3_emb @ sketch).numpy()
    s4_sketch = (s4_emb @ sketch).numpy()
    s3_gt = (s3_emb @ gt_emb).numpy()
    s4_gt = (s4_emb @ gt_emb).numpy()
    map_i = int(np.argmax(s3_probs))
    s4_i = int(np.argmax(s4_sketch))
    probs = np.asarray(s3_probs, dtype=np.float64)
    probs = probs / max(probs.sum(), 1e-12)
    entropy = float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum() / np.log(len(probs)))
    return {
        "s3_prompt": s3_prompts[map_i],
        "s4_prompt": s4_raw[s4_i],
        "s3_sketch": float(s3_sketch[map_i]),
        "s3_best_sketch": float(s3_sketch.max()),
        "s4_sketch": float(s4_sketch[s4_i]),
        "s3_gt": float(s3_gt[map_i]),
        "s4_gt": float(s4_gt[s4_i]),
        "s4_first_gt": float(s4_gt[0]),
        "s3_entropy": entropy,
        "s4_better": float(s4_gt[s4_i] > s3_gt[map_i]),
    }


def _switch_mean(rows: Sequence[Dict], threshold: float, key: str = "s3_sketch") -> Tuple[float, float]:
    chosen = []
    switched = 0
    for row in rows:
        if float(row[key]) >= threshold:
            chosen.append(float(row["s3_gt"]))
        else:
            chosen.append(float(row["s4_gt"]))
            switched += 1
    return _mean(chosen), switched / max(len(rows), 1)


def _best_threshold(rows: Sequence[Dict], key: str = "s3_sketch") -> Dict[str, float]:
    scores = [float(r[key]) for r in rows]
    grid = [-1e9, 1e9] + [float(x) for x in np.linspace(min(scores) - 1e-6, max(scores) + 1e-6, 41)]
    best_t, best_mean, best_rate = 1e9, -1e9, 0.0
    for t in grid:
        mean, rate = _switch_mean(rows, t, key)
        # Prefer the higher threshold on a tie, which switches on fewer sketches.
        if mean > best_mean + 1e-12 or (abs(mean - best_mean) <= 1e-12 and t > best_t):
            best_t, best_mean, best_rate = t, mean, rate
    return {"threshold": best_t, "dev_gt_cos": best_mean, "dev_switch_rate": best_rate}


def _summarize(name: str, rows: Sequence[Dict], threshold: float) -> Dict[str, float | int | str]:
    if not rows:
        return {"split": name, "n": 0}
    s3 = [float(r["s3_gt"]) for r in rows]
    s4 = [float(r["s4_gt"]) for r in rows]
    first = [float(r["s4_first_gt"]) for r in rows]
    switched, rate = _switch_mean(rows, threshold)
    score = np.asarray([float(r["s3_sketch"]) for r in rows])
    better = np.asarray([float(r["s4_better"]) > 0.5 for r in rows])
    return {
        "split": name,
        "n": len(rows),
        "always_s3_gt_cos": round(_mean(s3), 4),
        "always_s4_pick_gt_cos": round(_mean(s4), 4),
        "always_s4_first_gt_cos": round(_mean(first), 4),
        "switch_gt_cos": round(switched, 4),
        "switch_rate": round(rate, 4),
        "oracle_gt_cos": round(_mean([max(a, b) for a, b in zip(s3, s4)]), 4),
        "fraction_s4_closer": round(float(better.mean()), 4),
        "mean_s3_sketch_when_s4_closer": round(_mean(score[better].tolist()), 4),
        "mean_s3_sketch_when_s3_closer": round(_mean(score[~better].tolist()), 4),
        "auc_low_s3_score_finds_s4_win": round(_auc_low_score_predicts_positive(score, better), 4),
    }


def _propose_qwen(records: Sequence[ManifestRecord], data_root: Path, device: str, cache_path: Path) -> Dict[str, List[str]]:
    cache: Dict[str, List[str]] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    missing = [r for r in records if r.sample_id not in cache]
    if not missing:
        return cache
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    print(f"Generating Qwen proposals for {len(missing)} out-of-bank sketches...", flush=True)
    proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", local_files_only=True)
    vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct", torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()
    for i, rec in enumerate(missing, 1):
        img = load_sketch_at_prefix(rec, data_root, resolution=384, prefix_fraction=1.0)
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": VLM_SYSTEM_PROMPT}]}]
        prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[prompt], images=[img], padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            gen = vlm.generate(**inputs, max_new_tokens=220, do_sample=False)
        raw = proc.decode(gen[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        cache[rec.sample_id] = _parse_vlm_hypotheses(raw, k=5)
        if i % 10 == 0 or i == len(missing):
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
            print(f"  Qwen {i}/{len(missing)}: {cache[rec.sample_id][0][:80]}", flush=True)
    del vlm
    torch.cuda.empty_cache()
    return cache


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate an S3/Qwen confidence switch and out-of-bank nouns.")
    parser.add_argument("--checkpoint", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/checkpoints/belief_v2/clip_l14_scene_belief_v2.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/fs_coco"))
    parser.add_argument("--dev-manifest", type=Path, default=Path("artifacts/manifests/fscoco_dev.jsonl"))
    parser.add_argument("--eval-manifest", type=Path, default=Path("artifacts/manifests/fscoco_eval.jsonl"))
    parser.add_argument("--cohort-manifest", type=Path, default=Path("artifacts/manifests/fscoco_eval_cohort.jsonl"))
    parser.add_argument("--s3-manifest", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/manifests_final/fscoco_eval_S3_clip_l14_scene_hyps.jsonl"))
    parser.add_argument("--qwen-cache", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/manifests_final/qwen25vl_raw_candidates_cache.json"))
    parser.add_argument("--out", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/manifests_final/open_vocab_switch_results.json"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-ood-generate", type=int, default=120)
    args = parser.parse_args()

    device = args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    bank_captions: List[str] = list(ckpt["bank_captions"])
    bank = ckpt["bank_embeddings"]
    if not isinstance(bank, torch.Tensor):
        bank = torch.as_tensor(bank)
    bank_np = F.normalize(bank.float(), dim=-1).numpy()
    bank_concepts = set()
    bank_tokens = set()
    for caption in bank_captions:
        bank_concepts.update(extract_concepts(caption))
        bank_tokens.update(_content_tokens(caption))

    def _flags(rec: ManifestRecord) -> Dict[str, List[str]]:
        gt = rec.captions[0] if rec.captions else ""
        return {
            "missing_concepts": [c for c in extract_concepts(gt) if c not in bank_concepts],
            "novel_nouns": _novel_nouns(gt, bank_tokens),
        }

    eval_recs = read_manifest(args.eval_manifest)
    cohort_ids = {r.sample_id for r in read_manifest(args.cohort_manifest)}
    ood_recs = []
    concept_examples: Dict[str, int] = {}
    token_examples: Dict[str, int] = {}
    for rec in eval_recs:
        flags = _flags(rec)
        for c in flags["missing_concepts"]:
            concept_examples[c] = concept_examples.get(c, 0) + 1
        for t in flags["novel_nouns"]:
            token_examples[t] = token_examples.get(t, 0) + 1
        if flags["missing_concepts"] or flags["novel_nouns"]:
            ood_recs.append(rec)
    print(
        f"Full eval n={len(eval_recs)}. Out-of-bank sketches={len(ood_recs)}. "
        f"Missing concepts={concept_examples or '{}'}.",
        flush=True,
    )

    qwen_cache = json.loads(args.qwen_cache.read_text())
    need = [r for r in ood_recs if r.sample_id not in qwen_cache][: args.max_ood_generate]
    ood_cache_path = args.out.with_name("qwen25vl_ood_candidates_cache.json")
    if need:
        fresh = _propose_qwen(need, args.data_root, device, ood_cache_path)
        qwen_cache.update(fresh)

    dev_recs = [r for r in read_manifest(args.dev_manifest) if r.sample_id in qwen_cache][:200]
    s3_by_id = {r.sample_id: r for r in read_manifest(args.s3_manifest)}
    cohort_recs = [r for r in read_manifest(args.cohort_manifest) if r.sample_id in s3_by_id and r.sample_id in qwen_cache]
    ood_scored = [r for r in ood_recs if r.sample_id in qwen_cache]
    print(f"Dev cached={len(dev_recs)} cohort={len(cohort_recs)} ood-with-qwen={len(ood_scored)}", flush=True)

    model = CLIPModel.from_pretrained(str(ckpt["model_id"]), local_files_only=True)
    model.load_state_dict({**model.state_dict(), **{k: v for k, v in ckpt["vision_state_dict"].items()}})
    model = model.to(device).eval()
    proc = CLIPProcessor.from_pretrained(str(ckpt["model_id"]), local_files_only=True)
    img_res = int(ckpt.get("image_size", 336))
    text_cache: Dict[str, torch.Tensor] = {}

    def _score_built(recs: Sequence[ManifestRecord], prompts_of) -> List[Dict]:
        if not recs:
            return []
        sketches = _encode_images(model, proc, recs, args.data_root, img_res, device)
        rows = []
        for i, rec in enumerate(recs):
            s3_prompts, s3_probs = prompts_of(rec, sketches[i])
            raw = qwen_cache[rec.sample_id][:5]
            gt = rec.captions[0]
            row = _row_from_pools(sketches[i], s3_prompts, s3_probs, raw, gt, text_cache, model, proc, device)
            row["sample_id"] = rec.sample_id
            flags = _flags(rec)
            row["missing_concepts"] = flags["missing_concepts"]
            row["novel_nouns"] = flags["novel_nouns"]
            joined = " ".join(s3_prompts).lower()
            row["gt_concepts_missed_by_s3"] = [c for c in extract_concepts(gt) if c not in joined and c.replace(" ", "") not in joined.replace(" ", "")]
            rows.append(row)
            if (i + 1) % 50 == 0 or i + 1 == len(recs):
                print(f"  scored {i + 1}/{len(recs)}", flush=True)
        return rows

    def _dev_prompts(rec: ManifestRecord, sketch: torch.Tensor):
        sims = (sketch.numpy() @ bank_np.T).astype(np.float64)
        sel = mmr_select_hypotheses(sims, bank_np, num_select=5)
        logits = sims[sel] / float(ckpt["temperature_cat"])
        logits = logits - logits.max()
        probs = np.exp(logits)
        probs = probs / probs.sum()
        prompts = [clean_caption_to_photo_prompt(bank_captions[j]) for j in sel]
        return prompts, [float(p) for p in probs]

    def _saved_prompts(rec: ManifestRecord, sketch: torch.Tensor):
        pairs = sorted(s3_by_id[rec.sample_id].metadata["predicted_scene_hypotheses"].items(), key=lambda kv: -float(kv[1]))
        return [p[0] for p in pairs], [float(p[1]) for p in pairs]

    print("Scoring dev for the threshold...", flush=True)
    dev_rows = _score_built(dev_recs, _dev_prompts)
    tuned = _best_threshold(dev_rows, "s3_sketch")
    print(f"Dev-chosen threshold on S3 sketch cosine: {tuned}", flush=True)

    print("Scoring the 200-sketch cohort...", flush=True)
    cohort_rows = _score_built(cohort_recs, _saved_prompts)
    # Out-of-bank sketches outside the cohort still need S3 proposals from the bank.
    extra_ood = [r for r in ood_scored if r.sample_id not in s3_by_id]
    print(f"Scoring {len(extra_ood)} additional out-of-bank sketches...", flush=True)
    extra_rows = _score_built(extra_ood, _dev_prompts)
    cohort_by_id = {r["sample_id"]: r for r in cohort_rows}
    ood_rows = [cohort_by_id[r.sample_id] if r.sample_id in cohort_by_id else row for r, row in zip(extra_ood, extra_rows)]
    # Include cohort members that are themselves out of bank.
    extra_ids = {r["sample_id"] for r in extra_rows}
    for row in cohort_rows:
        if (row["missing_concepts"] or row["novel_nouns"]) and row["sample_id"] not in extra_ids:
            ood_rows.append(row)

    miss_rows = [r for r in cohort_rows if r["gt_concepts_missed_by_s3"]]
    threshold = float(tuned["threshold"])
    report = {
        "bank_captions": len(bank_captions),
        "bank_concepts": len(bank_concepts),
        "full_eval_n": len(eval_recs),
        "out_of_bank_n": len(ood_recs),
        "missing_concepts": dict(sorted(concept_examples.items(), key=lambda kv: -kv[1])[:40]),
        "missing_tokens": dict(sorted(token_examples.items(), key=lambda kv: -kv[1])[:40]),
        "dev_threshold": tuned,
        "dev": _summarize("dev", dev_rows, threshold),
        "cohort_200": _summarize("cohort_200", cohort_rows, threshold),
        "out_of_bank": _summarize("out_of_bank", ood_rows, threshold),
        "s3_missed_gt_concept": _summarize("s3_missed_gt_concept", miss_rows, threshold),
        "note": "gt_cos is cosine between the chosen string and the ground-truth caption. The switch keeps S3 when its sketch-text cosine is at least the dev threshold. oracle_gt_cos peeks at the caption and is not a deployable policy.",
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("dev_threshold", "dev", "cohort_200", "out_of_bank", "s3_missed_gt_concept", "out_of_bank_n", "missing_concepts")}, indent=2), flush=True)
    print(f"Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
