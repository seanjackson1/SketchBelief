#!/usr/bin/env python3
"""Train and temperature-calibrate a leakage-free sketch semantic belief model b_phi(z | S_k).

Strict zero-leakage guarantees:
1. Concept vocabulary and classifier weights are fit strictly on FS-COCO `train` (7,000 sketches).
2. Post-hoc temperature scaling T* is fit strictly on FS-COCO `dev` (1,000 sketches).
3. Inference on `eval_cohort` (200 sketches) reads ONLY the preprocessed sketch image S_k
   (never reading eval captions or reference photographs).
4. Writes a new derived manifest (`fscoco_eval_cohort_with_beliefs.jsonl`) without
   modifying the immutable frozen `fscoco_eval_cohort.jsonl`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from sketchbelief.data import ManifestRecord, preprocess_sketch, read_manifest, write_manifest
from sketchbelief.evaluation.metrics import compute_brier_score, compute_ece
from sketchbelief.utils import append_compute_log, set_deterministic_mode


# Curated concrete visual concept candidates (MS-COCO objects + common FS-COCO scene nouns).
# Filtered strictly by frequency in the FS-COCO `train` split captions.
CANDIDATE_CONCEPTS: List[str] = [
    "person", "man", "woman", "child", "boy", "girl", "people",
    "dog", "cat", "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "ship",
    "bench", "chair", "couch", "bed", "table", "desk", "toilet", "sink",
    "umbrella", "handbag", "suitcase", "kite", "surfboard", "skateboard", "ski", "snowboard",
    "ball", "tennis", "baseball", "frisbee",
    "bottle", "cup", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "pizza", "donut", "cake", "food",
    "tv", "laptop", "keyboard", "phone", "microwave", "oven", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "lamp", "mirror", "window", "door",
    "tree", "trees", "grass", "flower", "flowers", "mountain", "mountains", "snow",
    "beach", "ocean", "sea", "water", "river", "lake", "sky", "cloud", "clouds", "sun",
    "street", "road", "bridge", "building", "buildings", "house", "tower", "fence",
    "kitchen", "bedroom", "bathroom", "living room", "park", "field", "forest", "city",
    "sign", "traffic light", "fire hydrant", "stop sign",
]

SCENE_CONCEPTS: set[str] = {
    "park", "field", "forest", "street", "beach", "ocean", "river", "lake",
    "mountain", "city", "kitchen", "bedroom", "bathroom", "living room",
}
BACKGROUND_ONLY_CONCEPTS: set[str] = {
    "tree", "grass", "flower", "snow", "water", "sky", "cloud",
    "bridge", "building", "house", "tower", "fence",
}

# Normalize plural/synonym variants to canonical concept names
CANONICAL_MAP: Dict[str, str] = {
    "trees": "tree",
    "flowers": "flower",
    "mountains": "mountain",
    "clouds": "cloud",
    "buildings": "building",
    "people": "person",
    "man": "person",
    "woman": "person",
    "boy": "person",
    "girl": "person",
    "child": "person",
    "ship": "boat",
    "sea": "ocean",
    "road": "street",
}


def _extract_caption_concepts(caption: str, vocab_set: Optional[set[str]] = None) -> List[str]:
    """Extract canonical visual concepts from a caption string (used for train/dev labels & eval accuracy)."""
    text = re.sub(r"[^a-z\s]", " ", caption.lower())
    found: List[str] = []
    # Check multi-word concepts first, then single tokens
    for phrase in ("living room", "teddy bear", "traffic light", "fire hydrant", "stop sign"):
        if phrase in text:
            if vocab_set is None or phrase in vocab_set:
                found.append(phrase)
    tokens = text.split()
    for tok in tokens:
        cand = CANONICAL_MAP.get(tok, tok)
        if tok in CANDIDATE_CONCEPTS or cand in CANDIDATE_CONCEPTS:
            if vocab_set is None or cand in vocab_set:
                if cand not in found:
                    found.append(cand)
    return found


def build_train_vocabulary(
    train_records: List[ManifestRecord],
    min_count: int = 25,
    max_concepts: int = 64,
) -> List[str]:
    """Build concept vocabulary strictly from FS-COCO train captions."""
    counts: Counter[str] = Counter()
    for rec in train_records:
        cap = rec.captions[0] if rec.captions else ""
        for c in _extract_caption_concepts(cap, vocab_set=None):
            counts[c] += 1
    vocab = [c for c, cnt in counts.most_common(max_concepts) if cnt >= min_count]
    vocab.append("<unk>")
    return vocab


def build_label_targets(
    records: List[ManifestRecord],
    concept_to_idx: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return primary single-label index, soft distribution, and binary multi-hot matrix."""
    num_classes = len(concept_to_idx)
    unk_idx = concept_to_idx["<unk>"]
    primary = np.full(len(records), unk_idx, dtype=np.int64)
    soft_dist = np.zeros((len(records), num_classes), dtype=np.float32)
    binary_hot = np.zeros((len(records), num_classes), dtype=np.float32)
    vocab_set = set(concept_to_idx.keys()) - {"<unk>"}

    for i, rec in enumerate(records):
        cap = rec.captions[0] if rec.captions else ""
        concepts = _extract_caption_concepts(cap, vocab_set=vocab_set)
        if not concepts:
            primary[i] = unk_idx
            soft_dist[i, unk_idx] = 1.0
            binary_hot[i, unk_idx] = 1.0
        else:
            primary[i] = concept_to_idx[concepts[0]]
            for c in concepts:
                soft_dist[i, concept_to_idx[c]] = 1.0
                binary_hot[i, concept_to_idx[c]] = 1.0
            soft_dist[i] /= soft_dist[i].sum()
    return primary, soft_dist, binary_hot


@torch.inference_mode()
def extract_sketch_clip_embeddings(
    records: List[ManifestRecord],
    data_root: Path,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
    batch_size: int = 256,
    resolution: int = 224,
) -> torch.Tensor:
    """Extract L2-normalized CLIP image embeddings purely from preprocessed sketches S_k."""
    def _load_one(rec: ManifestRecord) -> Image.Image:
        sk_path = Path(rec.sketch_path)
        if not sk_path.is_absolute():
            sk_path = (data_root / sk_path).resolve()
        sk_img, _, _ = preprocess_sketch(
            sk_path,
            resolution=resolution,
            line_polarity="black_on_white",
            pad_mode="letterbox",
            source_polarity="auto",
        )
        return sk_img

    feats: List[torch.Tensor] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            imgs = list(pool.map(_load_one, chunk))
            inputs = processor(images=imgs, return_tensors="pt").to(device)
            out = model.get_image_features(**inputs)
            if not isinstance(out, torch.Tensor):
                out = out.pooler_output
            out = F.normalize(out.float(), p=2, dim=-1)
            feats.append(out.cpu())
            done = min(start + batch_size, len(records))
            if done % 2048 < batch_size or done == len(records):
                print(f"  extracted {done}/{len(records)} sketches", flush=True)
    return torch.cat(feats, dim=0)


@torch.inference_mode()
def extract_concept_text_embeddings(
    vocab: List[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
) -> torch.Tensor:
    """Extract L2-normalized CLIP text embeddings for zero-shot prior initialization."""
    prompts = [
        "a simple line sketch of a natural scene" if c == "<unk>" else f"a freehand line sketch of a {c}"
        for c in vocab
    ]
    inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
    out = model.get_text_features(**inputs)
    if not isinstance(out, torch.Tensor):
        out = out.pooler_output
    return F.normalize(out.float(), p=2, dim=-1).cpu()


def evaluate_belief_probs(
    probs: np.ndarray,
    primary_labels: np.ndarray,
    multi_hot: np.ndarray,
) -> Dict[str, float]:
    """Compute Top-1, Top-5, multi-label hit@1, Brier score, and 10-bin ECE."""
    n, c = probs.shape
    top1_pred = np.argmax(probs, axis=1)
    top5_pred = np.argsort(-probs, axis=1)[:, :5]

    top1_acc = float(np.mean(top1_pred == primary_labels))
    top5_acc = float(np.mean([primary_labels[i] in top5_pred[i] for i in range(n)]))
    any_concept_top1 = float(np.mean([multi_hot[i, top1_pred[i]] > 0 for i in range(n)]))
    any_concept_top5 = float(np.mean([np.any(multi_hot[i, top5_pred[i]] > 0) for i in range(n)]))

    # Multi-class Brier score against soft target distribution
    brier_vals = [float(compute_brier_score(probs[i], multi_hot[i]).value or 0.0) for i in range(n)]
    confidences = np.max(probs, axis=1)
    correct_any = np.array([1.0 if multi_hot[i, top1_pred[i]] > 0 else 0.0 for i in range(n)], dtype=np.float64)
    ece_mv = compute_ece(confidences, correct_any, n_bins=10)

    # Mean normalized entropy
    eps = 1e-12
    ent = -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=1) / np.log(c)

    return {
        "top1_primary_acc": round(top1_acc, 4),
        "top5_primary_acc": round(top5_acc, 4),
        "top1_any_concept_acc": round(any_concept_top1, 4),
        "top5_any_concept_acc": round(any_concept_top5, 4),
        "brier_score": round(float(np.mean(brier_vals)), 4),
        "ece_10bin": round(float(ece_mv.value or 0.0), 4),
        "mean_normalized_entropy": round(float(np.mean(ent)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & calibrate FS-COCO sketch belief model b_phi(z | S_k).")
    parser.add_argument("--data-root", type=Path, default=Path("data/fs_coco"))
    parser.add_argument("--train-manifest", type=Path, default=Path("artifacts/manifests/fscoco_train.jsonl"))
    parser.add_argument("--dev-manifest", type=Path, default=Path("artifacts/manifests/fscoco_dev.jsonl"))
    parser.add_argument("--eval-manifest", type=Path, default=Path("artifacts/manifests/fscoco_eval_cohort.jsonl"))
    parser.add_argument("--out-eval-manifest", type=Path, default=Path("artifacts/manifests/fscoco_eval_cohort_with_beliefs.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/belief_models"))
    parser.add_argument("--model-id", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--top-k-store", type=int, default=8)
    parser.add_argument("--compute-log", type=Path, default=Path("docs/compute_log.csv"))
    args = parser.parse_args()

    set_deterministic_mode(args.seed, device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    start_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    train_recs = read_manifest(args.train_manifest)
    dev_recs = read_manifest(args.dev_manifest)
    eval_recs = read_manifest(args.eval_manifest)

    # 1. Build vocabulary strictly from train split
    vocab = build_train_vocabulary(train_recs, min_count=25, max_concepts=64)
    concept_to_idx = {c: i for i, c in enumerate(vocab)}
    print(f"Built train-only concept vocabulary: {len(vocab)} classes (including <unk>)")

    y_train_pri, y_train_soft, y_train_bin = build_label_targets(train_recs, concept_to_idx)
    y_dev_pri, y_dev_soft, y_dev_bin = build_label_targets(dev_recs, concept_to_idx)
    y_eval_pri, y_eval_soft, y_eval_bin = build_label_targets(eval_recs, concept_to_idx)

    # 2. Extract CLIP pixel tensors (purely from sketch images S_k) and fine-tune last vision blocks
    clip_model = CLIPModel.from_pretrained(args.model_id, local_files_only=True).to(device)
    clip_model.eval()
    processor = CLIPProcessor.from_pretrained(args.model_id, local_files_only=True)
    text_emb = extract_concept_text_embeddings(vocab, clip_model, processor, device)

    def _prepare_pixel_values(recs: List[ManifestRecord]) -> torch.Tensor:
        def _load_one(rec: ManifestRecord) -> Image.Image:
            sk_path = Path(rec.sketch_path)
            if not sk_path.is_absolute():
                sk_path = (args.data_root / sk_path).resolve()
            sk_img, _, _ = preprocess_sketch(
                sk_path,
                resolution=224,
                line_polarity="black_on_white",
                pad_mode="letterbox",
                source_polarity="auto",
            )
            return sk_img

        chunks: List[torch.Tensor] = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for start in range(0, len(recs), 256):
                imgs = list(pool.map(_load_one, recs[start : start + 256]))
                pv = processor(images=imgs, return_tensors="pt")["pixel_values"].half()
                chunks.append(pv)
        return torch.cat(chunks, dim=0)

    print("Preparing 224x224 CLIP sketch tensors (train=7000, dev=1000, eval=200)...", flush=True)
    pv_train = _prepare_pixel_values(train_recs)
    pv_dev = _prepare_pixel_values(dev_recs)
    pv_eval = _prepare_pixel_values(eval_recs)

    # Freeze text model & early vision layers; unfreeze last 4 vision encoder layers + proj
    for p in clip_model.parameters():
        p.requires_grad_(False)
    num_layers = len(clip_model.vision_model.encoder.layers)
    for layer in clip_model.vision_model.encoder.layers[max(0, num_layers - 4) :]:
        for p in layer.parameters():
            p.requires_grad_(True)
    for p in clip_model.vision_model.post_layernorm.parameters():
        p.requires_grad_(True)
    for p in clip_model.visual_projection.parameters():
        p.requires_grad_(True)

    # 3. Fine-tune vision tail + residual-prototype head on train ONLY
    num_classes = len(vocab)
    dim = int(text_emb.shape[1])

    class ResidualBeliefHead(nn.Module):
        def __init__(self, in_dim: int, out_dim: int, proto: torch.Tensor) -> None:
            super().__init__()
            self.linear = nn.Linear(in_dim, out_dim)
            with torch.no_grad():
                self.linear.weight.copy_(proto * 10.0)
                self.linear.bias.fill_(-2.0)
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, out_dim),
            )
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x) + 0.5 * self.mlp(x)

    head = ResidualBeliefHead(dim, num_classes, text_emb.to(device)).to(device)

    yt_bin = torch.from_numpy(y_train_bin)
    yd = torch.from_numpy(y_dev_soft).to(device)
    yd_bin = torch.from_numpy(y_dev_bin).to(device)

    vision_params = [p for p in clip_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": vision_params, "lr": 3e-5, "weight_decay": 1e-4},
            {"params": head.parameters(), "lr": 3e-3, "weight_decay": args.weight_decay},
        ]
    )
    ft_epochs = 12
    batch_size = 128
    best_dev_loss = float("inf")
    best_head_state = None
    best_vision_state = None

    def _encode_pv(pv: torch.Tensor) -> torch.Tensor:
        out = clip_model.get_image_features(pixel_values=pv)
        if not isinstance(out, torch.Tensor):
            out = out.pooler_output
        return F.normalize(out.float(), p=2, dim=-1)

    for epoch in range(1, ft_epochs + 1):
        clip_model.vision_model.train()
        head.train()
        perm = torch.randperm(pv_train.shape[0])
        for start in range(0, pv_train.shape[0], batch_size):
            idx = perm[start : start + batch_size]
            xb = pv_train[idx].to(device=device, dtype=torch.float32)
            yb = yt_bin[idx].to(device=device)
            optimizer.zero_grad()
            emb = _encode_pv(xb)
            logits = head(emb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            optimizer.step()

        clip_model.eval()
        head.eval()
        dev_logits_list: List[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, pv_dev.shape[0], 256):
                xb = pv_dev[start : start + 256].to(device=device, dtype=torch.float32)
                dev_logits_list.append(head(_encode_pv(xb)))
            dev_logits = torch.cat(dev_logits_list, dim=0)
            dev_loss = float(F.binary_cross_entropy_with_logits(dev_logits, yd_bin).item())
            if dev_loss < best_dev_loss:
                best_dev_loss = dev_loss
                best_head_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                best_vision_state = {
                    k: v.detach().cpu().clone()
                    for k, v in clip_model.state_dict().items()
                    if any(k.startswith(p) for p in ("vision_model.", "visual_projection."))
                }
        print(f"  epoch {epoch:02d}/{ft_epochs} | dev_bce={dev_loss:.4f}", flush=True)

    assert best_head_state is not None and best_vision_state is not None
    head.load_state_dict({k: v.to(device) for k, v in best_head_state.items()})
    clip_model.load_state_dict({**clip_model.state_dict(), **{k: v.to(device) for k, v in best_vision_state.items()}})
    clip_model.eval()
    head.eval()

    with torch.no_grad():
        dev_logits_raw = torch.cat(
            [head(_encode_pv(pv_dev[s : s + 256].to(device=device, dtype=torch.float32))) for s in range(0, pv_dev.shape[0], 256)],
            dim=0,
        )
        eval_logits_raw = torch.cat(
            [head(_encode_pv(pv_eval[s : s + 256].to(device=device, dtype=torch.float32))) for s in range(0, pv_eval.shape[0], 256)],
            dim=0,
        )
        dev_probs_raw = F.softmax(dev_logits_raw, dim=-1).cpu().numpy()
        eval_probs_raw = F.softmax(eval_logits_raw, dim=-1).cpu().numpy()
    best_state = best_head_state

    # 4. Properly separated post-hoc calibration on dev split:
    #    - Multi-label sigmoid logits are calibrated by minimizing multi-label BCE (and verifying Brier).
    #    - Categorical softmax probabilities (over mutually exclusive single-label targets) are calibrated via categorical NLL.
    best_t_bce = 1.0
    best_dev_bce = float("inf")
    with torch.no_grad():
        for cand_t in np.geomspace(0.2, 5.0, 200):
            bce_val = float(F.binary_cross_entropy_with_logits(dev_logits_raw / float(cand_t), yd_bin).item())
            if bce_val < best_dev_bce:
                best_dev_bce = bce_val
                best_t_bce = float(cand_t)

    best_t_cat = 1.0
    best_dev_nll = float("inf")
    yd_pri = torch.from_numpy(y_dev_pri).to(device)
    with torch.no_grad():
        for cand_t in np.geomspace(0.2, 5.0, 200):
            nll = float(F.cross_entropy(dev_logits_raw / float(cand_t), yd_pri).item())
            if nll < best_dev_nll:
                best_dev_nll = nll
                best_t_cat = float(cand_t)

    temp_star = best_t_bce
    print(
        f"Calibrated temperatures: T_bce={best_t_bce:.4f} (dev BCE={best_dev_bce:.4f}), "
        f"T_cat={best_t_cat:.4f} (dev primary NLL={best_dev_nll:.4f})",
        flush=True,
    )

    with torch.no_grad():
        dev_probs_cal = F.softmax(dev_logits_raw / best_t_cat, dim=-1).cpu().numpy()
        eval_probs_cal = F.softmax(eval_logits_raw / best_t_cat, dim=-1).cpu().numpy()
        dev_sig_raw = torch.sigmoid(dev_logits_raw).cpu().numpy()
        dev_sig_cal = torch.sigmoid(dev_logits_raw / best_t_bce).cpu().numpy()
        eval_sig_raw = torch.sigmoid(eval_logits_raw).cpu().numpy()
        eval_sig_cal = torch.sigmoid(eval_logits_raw / best_t_bce).cpu().numpy()

    def _multilabel_stats(sig_probs: np.ndarray, bin_targets: np.ndarray) -> Dict[str, float]:
        brier = float(np.mean((sig_probs - bin_targets) ** 2))
        eps = 1e-7
        p_clip = np.clip(sig_probs, eps, 1.0 - eps)
        bce = float(-np.mean(bin_targets * np.log(p_clip) + (1.0 - bin_targets) * np.log(1.0 - p_clip)))
        ece_mv = compute_ece(sig_probs.ravel(), bin_targets.ravel(), n_bins=10)
        return {
            "multilabel_bce": round(bce, 4),
            "multilabel_brier": round(brier, 4),
            "multilabel_marginal_ece": round(float(ece_mv.value or 0.0), 4),
        }

    dev_metrics_raw = {**evaluate_belief_probs(dev_probs_raw, y_dev_pri, y_dev_soft), **_multilabel_stats(dev_sig_raw, y_dev_bin)}
    dev_metrics_cal = {**evaluate_belief_probs(dev_probs_cal, y_dev_pri, y_dev_soft), **_multilabel_stats(dev_sig_cal, y_dev_bin)}
    eval_metrics_raw = {**evaluate_belief_probs(eval_probs_raw, y_eval_pri, y_eval_soft), **_multilabel_stats(eval_sig_raw, y_eval_bin)}
    eval_metrics_cal = {**evaluate_belief_probs(eval_probs_cal, y_eval_pri, y_eval_soft), **_multilabel_stats(eval_sig_cal, y_eval_bin)}

    # 5. Save COMPLETE checkpoint (both head AND fine-tuned vision encoder weights) + metrics + derived eval manifest
    ckpt_path = args.out_dir / "fscoco_clip_belief_v1.pt"
    torch.save(
        {
            "model_id": args.model_id,
            "vocab": vocab,
            "state_dict": best_state,
            "vision_state_dict": best_vision_state,
            "temperature": temp_star,
            "temperature_bce": best_t_bce,
            "temperature_cat": best_t_cat,
            "seed": args.seed,
            "train_size": len(train_recs),
            "dev_size": len(dev_recs),
        },
        ckpt_path,
    )

    obj_indices = [i for i, c in enumerate(vocab) if c != "<unk>" and c not in SCENE_CONCEPTS and c not in BACKGROUND_ONLY_CONCEPTS]
    scene_indices = [i for i, c in enumerate(vocab) if c != "<unk>" and c in SCENE_CONCEPTS]
    eval_sig = eval_sig_cal

    enriched_recs: List[ManifestRecord] = []
    for i, rec in enumerate(eval_recs):
        p = eval_probs_cal[i]
        sig = eval_sig[i]
        # Overall top-K non-<unk> concepts
        non_unk_idx = [j for j in np.argsort(-p) if vocab[j] != "<unk>"][: args.top_k_store]
        top_probs = {vocab[j]: float(p[j]) for j in non_unk_idx if float(p[j]) > 1e-6}
        total = sum(top_probs.values())
        if total > 0:
            top_probs = {k: round(v / total, 6) for k, v in top_probs.items()}

        # Split object and scene distributions (normalized independently from calibrated sigmoid scores)
        obj_sorted = sorted(obj_indices, key=lambda j: -float(sig[j]))[: args.top_k_store]
        obj_raw = {vocab[j]: float(sig[j]) for j in obj_sorted if float(sig[j]) > 1e-6}
        obj_sum = sum(obj_raw.values())
        obj_probs = {k: round(v / obj_sum, 6) for k, v in obj_raw.items()} if obj_sum > 0 else {}

        scene_sorted = sorted(scene_indices, key=lambda j: -float(sig[j]))[: args.top_k_store]
        scene_raw = {vocab[j]: float(sig[j]) for j in scene_sorted if float(sig[j]) > 1e-6}
        scene_sum = sum(scene_raw.values())
        scene_probs = {k: round(v / scene_sum, 6) for k, v in scene_raw.items()} if scene_sum > 0 else {}

        new_meta = dict(rec.metadata)
        new_meta["predicted_concept_probs"] = top_probs
        new_meta["predicted_object_probs"] = obj_probs
        new_meta["predicted_scene_probs"] = scene_probs
        new_meta["belief_model_id"] = "fscoco_clip_belief_v2"
        new_meta["belief_temperature"] = round(temp_star, 4)
        enriched_recs.append(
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
                metadata=new_meta,
            )
        )
    write_manifest(enriched_recs, args.out_eval_manifest)

    elapsed_s = time.monotonic() - t0
    end_utc = datetime.now(timezone.utc).isoformat()
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        if device.startswith("cuda")
        else 0.0
    )
    wall_hours = elapsed_s / 3600.0
    gpu_hours = wall_hours if device.startswith("cuda") else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"

    report = {
        "belief_model_id": "fscoco_clip_belief_v1",
        "backbone": args.model_id,
        "vocab_size": len(vocab),
        "vocab": vocab,
        "train_size": len(train_recs),
        "dev_size": len(dev_recs),
        "eval_size": len(eval_recs),
        "temperature_star": round(temp_star, 4),
        "dev_metrics_uncalibrated": dev_metrics_raw,
        "dev_metrics_calibrated": dev_metrics_cal,
        "eval_metrics_uncalibrated": eval_metrics_raw,
        "eval_metrics_calibrated": eval_metrics_cal,
        "elapsed_seconds": round(elapsed_s, 2),
        "peak_vram_mb": peak_vram_mb,
        "checkpoint_path": str(ckpt_path),
        "enriched_eval_manifest": str(args.out_eval_manifest),
    }
    metrics_path = args.out_dir / "fscoco_clip_belief_v1_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    append_compute_log(
        log_path=args.compute_log,
        run_id="belief_fscoco_clip_v1",
        start_utc=start_utc,
        end_utc=end_utc,
        device_type=gpu_name,
        device_count=1 if device.startswith("cuda") else 0,
        wall_hours=wall_hours,
        gpu_hours=gpu_hours,
        rate_usd_per_gpu_hour=0.59 if device.startswith("cuda") else 0.0,
        notes=f"train=7000, dev=1000, eval=200, vocab={len(vocab)}, T*={temp_star:.3f}, peak_vram_mb={peak_vram_mb}",
    )

    print(json.dumps({k: v for k, v in report.items() if k != "vocab"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
