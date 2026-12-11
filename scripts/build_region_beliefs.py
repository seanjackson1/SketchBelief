#!/usr/bin/env python3
"""Score stroke clusters with the frozen CLIP-L/14 scene belief and write region masks.

No captions or reference photos are read. Each kept region stores its top non-scene
concept, the softmax distribution used to accept it, and a 64x64 mask in the same
letterboxed frame as ControlNet's 512px white-on-black sketch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
if os.path.isdir("/data/user_storage/ishaan/sketchbelief/hf_cache"):
    os.environ.setdefault("HF_HOME", "/data/user_storage/ishaan/sketchbelief/hf_cache")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation

from scripts.train_scene_belief_v2 import (
    BACKGROUND_ONLY_CONCEPTS,
    MultiLabelPresenceHead,
    SCENE_CONCEPTS,
)
from sketchbelief.beliefs.regions import cluster_strokes, concept_phrase
from sketchbelief.data import load_stroke_data, preprocess_sketch, read_manifest
from sketchbelief.data.preprocessing import render_strokes_to_image
from sketchbelief.utils import set_deterministic_mode


def _subset_strokes(stroke_data: dict, indices: List[int]) -> dict:
    strokes = stroke_data.get("strokes", [])
    return {
        "width": int(stroke_data.get("width", 256)),
        "height": int(stroke_data.get("height", 256)),
        "strokes": [strokes[i] for i in indices],
    }


def _mask64(stroke_data: dict, indices: List[int], resolution: int = 512, dilate_px: int = 14) -> np.ndarray | None:
    rendered = render_strokes_to_image(_subset_strokes(stroke_data, indices), line_width=2, white_on_black=True)
    image, _, _ = preprocess_sketch(
        rendered,
        resolution=resolution,
        line_polarity="white_on_black",
        pad_mode="letterbox",
        source_polarity="white_on_black",
    )
    fg = np.asarray(image.convert("L"), dtype=np.uint8) >= 40
    if int(fg.sum()) < 8:
        return None
    fg = binary_dilation(fg, iterations=dilate_px)
    pooled = F.adaptive_max_pool2d(torch.from_numpy(fg.astype(np.float32))[None, None], (64, 64))
    mask = (pooled[0, 0].numpy() > 0.5).astype(np.uint8)
    if int(mask.sum()) < 4:
        return None
    return mask


def _clip_image(stroke_data: dict, indices: List[int], resolution: int) -> Image.Image:
    rendered = render_strokes_to_image(_subset_strokes(stroke_data, indices), line_width=2, white_on_black=False)
    image, _, _ = preprocess_sketch(
        rendered,
        resolution=resolution,
        line_polarity="black_on_white",
        pad_mode="letterbox",
        source_polarity="black_on_white",
    )
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description="Build regional concept masks for an S3 eval manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/fs_coco"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/data/user_storage/ishaan/sketchbelief/checkpoints/belief_v2/clip_l14_scene_belief_v2.pt"),
    )
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--out-masks", type=Path, required=True)
    parser.add_argument("--n-regions", type=int, default=4)
    parser.add_argument("--max-bound", type=int, default=3)
    parser.add_argument("--min-prob", type=float, default=0.35)
    parser.add_argument("--max-entropy", type=float, default=0.75)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_deterministic_mode(args.seed, device=args.device)
    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    vocab: List[str] = list(ckpt["vocab_full"])
    t_bce = float(ckpt["temperature_bce"])
    clip_res = int(ckpt.get("image_size", 336))

    from transformers import CLIPModel, CLIPProcessor

    clip_model = CLIPModel.from_pretrained(ckpt["model_id"], local_files_only=True)
    clip_model.load_state_dict({**clip_model.state_dict(), **ckpt["vision_state_dict"]})
    clip_model = clip_model.to(device).eval()
    processor = CLIPProcessor.from_pretrained(ckpt["model_id"], local_files_only=True)
    head = MultiLabelPresenceHead(int(ckpt["bank_embeddings"].shape[1]), len(vocab), torch.zeros((len(vocab), int(ckpt["bank_embeddings"].shape[1]))))
    head.load_state_dict(ckpt["l1_head_state_dict"])
    head = head.to(device).eval()

    eligible = [
        i
        for i, name in enumerate(vocab)
        if name != "<unk>" and name not in SCENE_CONCEPTS
    ]
    records = read_manifest(args.manifest)
    rows: List[dict] = []
    masks: Dict[str, np.ndarray] = {}
    n_bound = 0

    for rec in records:
        global_map = ""
        hyps = rec.metadata.get("predicted_scene_hypotheses") or {}
        if isinstance(hyps, dict) and hyps:
            global_map = max(hyps.items(), key=lambda kv: float(kv[1]))[0]
        entry = {"sample_id": rec.sample_id, "global_prompt": global_map, "regions": []}
        spath = Path(rec.stroke_path) if rec.stroke_path else None
        if spath is not None and not spath.is_absolute():
            spath = (args.data_root / spath).resolve()
        if spath is None or not spath.exists():
            rows.append(entry)
            continue
        stroke_data = load_stroke_data(spath)
        groups = cluster_strokes(stroke_data.get("strokes", []), n_regions=args.n_regions, seed=args.seed)
        crops: List[Image.Image] = []
        mask_list: List[np.ndarray] = []
        group_ids: List[List[int]] = []
        for group in groups:
            mask = _mask64(stroke_data, group)
            if mask is None:
                continue
            crops.append(_clip_image(stroke_data, group, clip_res))
            mask_list.append(mask)
            group_ids.append(group)
        if not crops:
            rows.append(entry)
            continue
        with torch.inference_mode():
            pixels = processor(images=crops, return_tensors="pt")["pixel_values"].to(device=device, dtype=torch.bfloat16)
            with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
                feats = clip_model.get_image_features(pixel_values=pixels)
                if not isinstance(feats, torch.Tensor):
                    feats = feats.pooler_output
            emb = F.normalize(feats.float(), p=2, dim=-1)
            logits = head(emb).float().cpu().numpy()

        accepted_masks: List[np.ndarray] = []
        for local_logits, mask, group in zip(logits, mask_list, group_ids):
            chosen = local_logits[eligible] / t_bce
            order = np.argsort(-chosen)[:5]
            top_logits = chosen[order]
            top_logits = top_logits - top_logits.max()
            probs = np.exp(top_logits)
            probs = probs / probs.sum()
            entropy = float(-(probs * np.log(np.clip(probs, 1e-8, 1.0))).sum() / np.log(len(probs)))
            concept = vocab[eligible[int(order[0])]]
            prob = float(probs[0])
            if prob < args.min_prob or entropy > args.max_entropy:
                continue
            if concept in BACKGROUND_ONLY_CONCEPTS and prob < 0.55:
                continue
            entry["regions"].append(
                {
                    "concept": concept,
                    "phrase": concept_phrase(concept),
                    "prob": round(prob, 4),
                    "normalized_entropy": round(entropy, 4),
                    "n_strokes": len(group),
                    "distribution": [
                        {"concept": vocab[eligible[int(order[j])]], "prob": round(float(probs[j]), 4)}
                        for j in range(len(order))
                    ],
                }
            )
            accepted_masks.append(mask)
        # Keep the most peaked regions when more than max_bound survive.
        if len(entry["regions"]) > args.max_bound:
            order = sorted(range(len(entry["regions"])), key=lambda i: -entry["regions"][i]["prob"])
            keep = sorted(order[: args.max_bound])
            entry["regions"] = [entry["regions"][i] for i in keep]
            accepted_masks = [accepted_masks[i] for i in keep]
        if accepted_masks:
            masks[rec.sample_id] = np.stack(accepted_masks, axis=0)
            n_bound += len(accepted_masks)
        rows.append(entry)
        if len(rows) % 25 == 0:
            print(f"  scored {len(rows)}/{len(records)} sketches, bound regions so far {n_bound}", flush=True)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_masks.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    np.savez_compressed(args.out_masks, **masks)
    n_with = sum(1 for row in rows if row["regions"])
    print(
        f"Wrote {len(rows)} region records ({n_with} with a bound region, {n_bound} regions) "
        f"to {args.out_jsonl}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
