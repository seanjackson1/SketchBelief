#!/usr/bin/env python3
"""Standalone sketch-only inference for two-level CLIP-L/14@336 scene belief model (S3).

Loads `clip_l14_scene_belief_v2.pt` (fine-tuned vision blocks, Level-1 multi-label head,
6,017 deduplicated train-only scene caption bank, and dev-calibrated T_bce / T_cat) and
enriches any target manifest strictly from its sketch inputs (zero caption/image leakage).
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if os.path.isdir("/data/user_storage/ishaan/sketchbelief/hf_cache"):
    os.environ.setdefault("HF_HOME", "/data/user_storage/ishaan/sketchbelief/hf_cache")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from scripts.train_scene_belief_v2 import (
    BACKGROUND_ONLY_CONCEPTS,
    MultiLabelPresenceHead,
    SCENE_CONCEPTS,
    clean_caption_to_photo_prompt,
    load_sketch_at_prefix,
    mmr_select_hypotheses,
)
from sketchbelief.data import ManifestRecord, read_manifest, write_manifest
from sketchbelief.utils import set_deterministic_mode


def composed_scene_prompts(objects: Sequence[str], scenes: Sequence[str]) -> List[str]:
    """Five distinct scene strings built from Level-1 object and setting names."""
    objs = [name.replace("_", " ") for name in objects if name] or ["object"]
    settings = [name.replace("_", " ") for name in scenes if name] or ["outdoor scene"]

    def obj(index: int) -> str:
        return objs[min(index, len(objs) - 1)]

    def setting(index: int) -> str:
        return settings[min(index, len(settings) - 1)]

    candidates = [
        f"a photo of a {obj(0)}",
        f"a photo of a {obj(0)} in a {setting(0)}",
        f"a photo of a {obj(0)} and a {obj(1)}",
        f"a photo of a {obj(0)} and a {obj(1)} in a {setting(0)}",
        f"a photo of a {obj(2)} in a {setting(1)}",
        f"a photo of a {obj(1)} in a {setting(0)}",
        f"a wide photo of a {obj(0)} in a {setting(0)}",
    ]
    chosen: List[str] = []
    for prompt in candidates:
        if prompt not in chosen:
            chosen.append(prompt)
        if len(chosen) == 5:
            break
    return chosen


def _scores_to_maps(prompts: Sequence[str], raw_scores: np.ndarray, t_cat: float) -> tuple[Dict[str, float], Dict[str, float]]:
    """Pair each prompt with its raw cosine and its calibrated categorical probability."""
    merged: Dict[str, float] = {}
    for prompt, raw in zip(prompts, raw_scores.tolist()):
        value = float(raw)
        if prompt not in merged or value > merged[prompt]:
            merged[prompt] = value
    keys = list(merged.keys())
    raw = np.asarray([merged[key] for key in keys], dtype=np.float64)
    logits = raw / float(t_cat)
    logits = logits - np.max(logits)
    probs = np.exp(logits)
    probs = probs / probs.sum()
    scores = {key: float(merged[key]) for key in keys}
    calibrated = {key: round(float(prob), 6) for key, prob in zip(keys, probs)}
    return scores, calibrated


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict S3 calibrated scene hypotheses on a sketch manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/fs_coco"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/data/user_storage/ishaan/sketchbelief/checkpoints/belief_v2/clip_l14_scene_belief_v2.pt"),
    )
    parser.add_argument("--num-hypotheses", type=int, default=5)
    parser.add_argument(
        "--hypothesis-source",
        choices=("bank", "composed"),
        default="bank",
        help="bank retrieves train captions. composed builds strings from Level-1 detections and scores them with the same tower.",
    )
    parser.add_argument("--prefix-fraction", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_deterministic_mode(args.seed, device=args.device)
    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_id: str = ckpt["model_id"]
    img_res: int = int(ckpt.get("image_size", 336))
    vocab_full: List[str] = list(ckpt["vocab_full"])
    vocab_44: List[str] = list(ckpt["vocab_44"])
    t_bce: float = float(ckpt["temperature_bce"])
    t_cat: float = float(ckpt["temperature_cat"])
    bank_captions: List[str] = list(ckpt["bank_captions"])
    bank_emb_np: np.ndarray = ckpt["bank_embeddings"].float().numpy()

    clip_model = CLIPModel.from_pretrained(model_id, local_files_only=True)
    clip_model.load_state_dict({**clip_model.state_dict(), **ckpt["vision_state_dict"]})
    clip_model = clip_model.to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)

    dim = int(bank_emb_np.shape[1])
    dummy_proto = torch.zeros((len(vocab_full), dim), dtype=torch.float32)
    l1_head = MultiLabelPresenceHead(dim, len(vocab_full), dummy_proto)
    l1_head.load_state_dict(ckpt["l1_head_state_dict"])
    l1_head = l1_head.to(device).eval()

    recs = read_manifest(args.manifest)
    print(f"Enriching {len(recs)} sketches from {args.manifest} using {args.checkpoint.name} on {device}...", flush=True)

    def _load_one(r: ManifestRecord) -> Image.Image:
        return load_sketch_at_prefix(r, args.data_root, resolution=img_res, prefix_fraction=args.prefix_fraction)

    embs_list: List[np.ndarray] = []
    l1_list: List[np.ndarray] = []
    with ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
        for s in range(0, len(recs), 128):
            imgs = list(pool.map(_load_one, recs[s : s + 128]))
            pv = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device=device, dtype=torch.bfloat16)
            with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
                out = clip_model.get_image_features(pixel_values=pv)
                if not isinstance(out, torch.Tensor):
                    out = out.pooler_output
            e = F.normalize(out.float(), p=2, dim=-1)
            embs_list.append(e.cpu().numpy())
            l1_list.append(l1_head(e).cpu().numpy())

    sk_emb = np.concatenate(embs_list, axis=0)
    l1_logits = np.concatenate(l1_list, axis=0)
    l1_sig = 1.0 / (1.0 + np.exp(-l1_logits / t_bce))

    c2i = {c: i for i, c in enumerate(vocab_full)}
    obj44_idx = [c2i[c] for c in vocab_44 if c != "<unk>" and c not in SCENE_CONCEPTS and c not in BACKGROUND_ONLY_CONCEPTS and c in c2i]
    scene44_idx = [c2i[c] for c in vocab_44 if c != "<unk>" and c in SCENE_CONCEPTS and c in c2i]

    sim_bank = sk_emb @ bank_emb_np.T
    score_maps: List[Dict[str, float]] = []
    hyps: List[Dict[str, float]] = []
    if args.hypothesis_source == "bank":
        for i in range(sk_emb.shape[0]):
            sel = mmr_select_hypotheses(sim_bank[i], bank_emb_np, num_select=args.num_hypotheses)
            prompts = [clean_caption_to_photo_prompt(bank_captions[int(idx)]) for idx in sel]
            scores, calibrated = _scores_to_maps(prompts, sim_bank[i, sel], t_cat)
            score_maps.append(scores)
            hyps.append(calibrated)
    else:
        prompt_lists: List[List[str]] = []
        for i in range(sk_emb.shape[0]):
            sig = l1_sig[i]
            obj_names = [vocab_full[j] for j in sorted(obj44_idx, key=lambda j: -float(sig[j]))[:4]]
            scene_names = [vocab_full[j] for j in sorted(scene44_idx, key=lambda j: -float(sig[j]))[:3]]
            prompt_lists.append(composed_scene_prompts(obj_names, scene_names))
        flat_prompts = [prompt for group in prompt_lists for prompt in group]
        text_rows: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(flat_prompts), 64):
                chunk = flat_prompts[start : start + 64]
                tokens = processor(text=chunk, return_tensors="pt", padding=True, truncation=True)
                tokens = {key: value.to(device) for key, value in tokens.items() if key in {"input_ids", "attention_mask"}}
                with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
                    text_out = clip_model.get_text_features(**tokens)
                    if not isinstance(text_out, torch.Tensor):
                        text_out = text_out.pooler_output if hasattr(text_out, "pooler_output") else text_out[0]
                text_rows.append(F.normalize(text_out.float(), p=2, dim=-1).cpu().numpy())
        text_emb = np.concatenate(text_rows, axis=0)
        cursor = 0
        for i, prompts in enumerate(prompt_lists):
            take = len(prompts)
            raw = sk_emb[i] @ text_emb[cursor : cursor + take].T
            cursor += take
            scores, calibrated = _scores_to_maps(prompts, raw, t_cat)
            score_maps.append(scores)
            hyps.append(calibrated)

    out_recs: List[ManifestRecord] = []
    for i, rec in enumerate(recs):
        sig = l1_sig[i]
        obj_sorted = sorted(obj44_idx, key=lambda j: -float(sig[j]))[:8]
        obj_raw = {vocab_full[j]: float(sig[j]) for j in obj_sorted if float(sig[j]) > 1e-6}
        obj_sum = sum(obj_raw.values())
        obj_probs = {k: round(v / obj_sum, 6) for k, v in obj_raw.items()} if obj_sum > 0 else {}

        sc_sorted = sorted(scene44_idx, key=lambda j: -float(sig[j]))[:8]
        sc_raw = {vocab_full[j]: float(sig[j]) for j in sc_sorted if float(sig[j]) > 1e-6}
        sc_sum = sum(sc_raw.values())
        sc_probs = {k: round(v / sc_sum, 6) for k, v in sc_raw.items()} if sc_sum > 0 else {}

        meta = dict(rec.metadata)
        meta["predicted_object_probs"] = obj_probs
        meta["predicted_scene_probs"] = sc_probs
        meta["predicted_multilabel_probs"] = {
            vocab_full[j]: round(float(sig[j]), 5) for j in np.argsort(-sig)[:10] if vocab_full[j] != "<unk>"
        }
        meta["predicted_scene_scores"] = score_maps[i]
        meta["predicted_scene_hypotheses"] = hyps[i]
        meta["hypothesis_source"] = args.hypothesis_source
        meta["belief_model_id"] = "clip_l14_scene_v2"
        meta["temperature_bce"] = round(t_bce, 4)
        meta["temperature_cat"] = round(t_cat, 4)
        out_recs.append(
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

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(out_recs, args.out_manifest)
    print(f"Wrote {len(out_recs)} S3-enriched records to {args.out_manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
