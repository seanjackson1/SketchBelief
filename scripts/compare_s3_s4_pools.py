#!/usr/bin/env python3
"""Compare S3 retrieval and S4 Qwen pools before any new generation.

For each eval sketch, the fine-tuned CLIP-L/14@336 tower scores every candidate
against the sketch and against the ground-truth caption. Temperature does not
change the MAP, so the pick is argmax sketch-text cosine.

Reports, for S3 prompts, S4 raw strings, S4 wrapped prompts, and their union:
  - cosine of the string CLIP would pick
  - cosine of the best string in the pool
  - how often the pick is the best string
  - how often a union pick comes from Qwen
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from sketchbelief.data import preprocess_sketch, read_manifest


def _as_pairs(raw: object) -> List[Tuple[str, float]]:
    if not isinstance(raw, dict):
        return []
    pairs = [(str(k), float(v)) for k, v in raw.items() if str(k).strip()]
    pairs.sort(key=lambda kv: -kv[1])
    return pairs


def _encode_text(model: CLIPModel, proc: CLIPProcessor, texts: Sequence[str], device: str) -> torch.Tensor:
    inp = proc(text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
    with torch.inference_mode():
        te = model.get_text_features(**inp)
        if not isinstance(te, torch.Tensor):
            te = te.pooler_output
    return F.normalize(te.float(), p=2, dim=-1)


def _pool_stats(sketch_cos: np.ndarray, gt_cos: np.ndarray) -> Dict[str, float]:
    pick = int(np.argmax(sketch_cos))
    best = int(np.argmax(gt_cos))
    return {
        "pick_gt_cos": float(gt_cos[pick]),
        "best_gt_cos": float(gt_cos[best]),
        "pick_is_best": float(pick == best),
        "pick_sketch_cos": float(sketch_cos[pick]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score S3 vs S4 vs union hypothesis pools.")
    parser.add_argument("--s3-manifest", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/manifests_final/fscoco_eval_S3_clip_l14_scene_hyps.jsonl"))
    parser.add_argument("--s4-manifest", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/manifests_final/fscoco_eval_S4_qwen25vl_calibrated.jsonl"))
    parser.add_argument("--belief-ckpt", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/checkpoints/belief_v2/clip_l14_scene_belief_v2.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/fs_coco"))
    parser.add_argument("--out", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/manifests_final/s3_s4_pool_comparison.json"))
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    s3 = {r.sample_id: r for r in read_manifest(args.s3_manifest)}
    s4 = {r.sample_id: r for r in read_manifest(args.s4_manifest)}
    ids = [i for i in s3 if i in s4]
    if len(ids) != len(s3) or len(ids) != len(s4):
        raise SystemExit(f"Manifest mismatch: s3={len(s3)} s4={len(s4)} overlap={len(ids)}")

    ckpt = torch.load(args.belief_ckpt, map_location="cpu", weights_only=True)
    clip_id = str(ckpt["model_id"])
    img_res = int(ckpt.get("image_size", 336))
    model = CLIPModel.from_pretrained(clip_id, local_files_only=True).to(device).eval()
    model.load_state_dict({**model.state_dict(), **{k: v.to(device) for k, v in ckpt["vision_state_dict"].items()}})
    proc = CLIPProcessor.from_pretrained(clip_id, local_files_only=True)
    print(f"Scoring {len(ids)} sketches with {clip_id} at {img_res}px on {device}", flush=True)

    rows: List[Dict[str, float]] = []
    union_from_s4 = 0
    for n, sample_id in enumerate(ids, 1):
        rec3, rec4 = s3[sample_id], s4[sample_id]
        s3_prompts = [text for text, _ in _as_pairs(rec3.metadata.get("predicted_scene_hypotheses"))]
        s4_raw = [str(x).strip() for x in rec4.metadata.get("vlm_raw_candidates", []) if str(x).strip()]
        s4_prompts = [text for text, _ in _as_pairs(rec4.metadata.get("predicted_scene_hypotheses"))]
        gt = rec4.captions[0] if rec4.captions else rec3.captions[0]
        if not s3_prompts or not s4_raw or not s4_prompts or not gt:
            raise SystemExit(f"Missing candidates for {sample_id}")

        sk_path = Path(rec3.sketch_path)
        if not sk_path.is_absolute():
            sk_path = (args.data_root / sk_path).resolve()
        sk_img, _, _ = preprocess_sketch(
            sk_path, resolution=img_res, line_polarity="black_on_white", pad_mode="letterbox", source_polarity="auto"
        )
        with torch.inference_mode():
            ie = model.get_image_features(**proc(images=[sk_img], return_tensors="pt").to(device))
            if not isinstance(ie, torch.Tensor):
                ie = ie.pooler_output
        ie = F.normalize(ie.float(), p=2, dim=-1)

        groups = {
            "s3_prompt": s3_prompts,
            "s4_raw": s4_raw,
            "s4_prompt": s4_prompts,
        }
        # Union is the prompts that would actually be sent to diffusion.
        groups["union"] = s3_prompts + s4_prompts
        encoded: Dict[str, torch.Tensor] = {}
        gt_emb = _encode_text(model, proc, [gt], device)
        for name, texts in groups.items():
            encoded[name] = _encode_text(model, proc, texts, device)

        row: Dict[str, float] = {}
        for name, emb in encoded.items():
            sketch_cos = (ie @ emb.T).squeeze(0).cpu().numpy()
            gt_cos = (gt_emb @ emb.T).squeeze(0).cpu().numpy()
            stats = _pool_stats(sketch_cos, gt_cos)
            for key, val in stats.items():
                row[f"{name}_{key}"] = val
            if name == "union":
                pick = int(np.argmax(sketch_cos))
                row["union_pick_is_s4"] = float(pick >= len(s3_prompts))
                if pick >= len(s3_prompts):
                    union_from_s4 += 1
        rows.append(row)
        if n % 25 == 0 or n == len(ids):
            print(f"  {n}/{len(ids)}", flush=True)

    def _mean(key: str) -> float:
        return round(float(np.mean([r[key] for r in rows])), 4)

    keys = sorted(rows[0])
    summary = {key: _mean(key) for key in keys}
    summary["n"] = len(rows)
    summary["union_pick_from_s4_count"] = union_from_s4
    report = {
        "n": len(rows),
        "scorer_ckpt": str(args.belief_ckpt),
        "note": "pick = argmax sketch-text cosine. best = argmax cosine to the ground-truth caption. union is S3 prompts plus S4 wrapped prompts.",
        "summary": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
