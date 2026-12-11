#!/usr/bin/env python3
"""Two-level sketch semantic belief model b_phi(z | S_k) using CLIP-ViT-L/14@336.

Separates:
  Level 1 (Multi-Label Presence): q_psi(y_j = 1 | S_k) over expanded train-only object/scene
    vocabulary, trained with multi-label BCE + random stroke-prefix augmentation (25-100%),
    calibrated strictly on `dev` by minimizing multi-label BCE (reporting Brier & marginal ECE).
  Level 2 (Categorical Scene Hypotheses): Contrastive sketch-scene scorer s_phi(S_k, z) trained
    with InfoNCE on FS-COCO `train` (S_k, caption) pairs (25-100% prefix augmentation).
    Constructs a mutually exclusive, MMR-deduplicated set of M coherent scene hypotheses Z(S_k)
    strictly from the `train` caption bank (or an external candidate pool such as Qwen2.5-VL),
    scores them with s_phi, and calibrates categorical temperature T_cat strictly on `dev` via
    categorical NLL (verifying Brier & 10-bin ECE on untouched `eval`).

Zero-leakage guarantee:
  - Vocabulary, train caption bank, vision fine-tuning, and Level-1/Level-2 heads use ONLY `train`.
  - Temperatures T_bce and T_cat are fit strictly on `dev`.
  - Inference on `eval_cohort` (and prefix splits) reads ONLY the sketch S_k (never eval captions/photos).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from sketchbelief.data import (
    ManifestRecord,
    extract_stroke_prefix,
    load_stroke_data,
    preprocess_sketch,
    read_manifest,
    write_manifest,
)
from sketchbelief.data.preprocessing import render_strokes_to_image
from sketchbelief.evaluation.metrics import (
    compute_brier_score,
    compute_categorical_nll,
    compute_ece,
    compute_multilabel_brier,
)
from sketchbelief.utils import append_compute_log, set_deterministic_mode

# Expanded concrete visual concept candidates (MS-COCO 80 objects + common FS-COCO scene nouns)
EXPANDED_CONCEPTS: List[str] = [
    "person", "man", "woman", "child", "boy", "girl", "people", "skier", "surfer", "rider",
    "dog", "cat", "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "lamb", "duck",
    "bicycle", "bike", "car", "motorcycle", "airplane", "plane", "bus", "train", "truck", "boat", "ship",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "sign",
    "backpack", "umbrella", "handbag", "tie", "suitcase",
    "frisbee", "skis", "ski", "snowboard", "ball", "kite", "baseball", "skateboard", "surfboard", "tennis",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "food",
    "chair", "couch", "sofa", "potted plant", "bed", "table", "desk", "toilet", "sink", "bathtub",
    "tv", "laptop", "mouse", "remote", "keyboard", "phone", "microwave", "oven", "toaster", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush", "lamp", "mirror", "window", "door",
    "tree", "trees", "grass", "flower", "flowers", "bush", "mountain", "mountains", "hill", "snow", "rock",
    "beach", "ocean", "sea", "water", "river", "lake", "pond", "sky", "cloud", "clouds", "sun",
    "street", "road", "sidewalk", "crosswalk", "track", "runway", "bridge", "building", "buildings", "house", "tower", "fence", "wall",
    "kitchen", "bedroom", "bathroom", "living room", "park", "field", "forest", "city", "airport", "station", "farm", "zoo", "stadium",
]

SCENE_CONCEPTS: set[str] = {
    "park", "field", "forest", "street", "beach", "ocean", "river", "lake",
    "mountain", "city", "kitchen", "bedroom", "bathroom", "living room",
    "airport", "station", "farm", "zoo", "stadium", "runway",
}
BACKGROUND_ONLY_CONCEPTS: set[str] = {
    "tree", "grass", "flower", "bush", "hill", "snow", "rock", "water", "sky",
    "cloud", "sun", "bridge", "building", "house", "tower", "fence", "wall",
    "sidewalk", "crosswalk", "track", "pond",
}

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
    "skier": "person",
    "surfer": "person",
    "rider": "person",
    "ship": "boat",
    "sea": "ocean",
    "road": "street",
    "plane": "airplane",
    "bike": "bicycle",
    "sofa": "couch",
    "skis": "ski",
    "lamb": "sheep",
}

MULTIWORD_CONCEPTS = (
    "living room", "teddy bear", "traffic light", "fire hydrant",
    "stop sign", "parking meter", "wine glass", "hot dog", "potted plant", "hair drier",
)


def extract_concepts(caption: str, vocab_set: Optional[set[str]] = None) -> List[str]:
    text = re.sub(r"[^a-z\s]", " ", caption.lower())
    found: List[str] = []
    for phrase in MULTIWORD_CONCEPTS:
        if phrase in text:
            if vocab_set is None or phrase in vocab_set:
                found.append(phrase)
    for tok in text.split():
        cand = CANONICAL_MAP.get(tok, tok)
        if tok in EXPANDED_CONCEPTS or cand in EXPANDED_CONCEPTS:
            if vocab_set is None or cand in vocab_set:
                if cand not in found:
                    found.append(cand)
    return found


def build_vocab(train_records: Sequence[ManifestRecord], min_count: int = 15, max_concepts: int = 96) -> List[str]:
    counts: Counter[str] = Counter()
    for rec in train_records:
        cap = rec.captions[0] if rec.captions else ""
        for c in extract_concepts(cap, vocab_set=None):
            counts[c] += 1
    vocab = [c for c, cnt in counts.most_common(max_concepts) if cnt >= min_count]
    vocab.append("<unk>")
    return vocab


def build_multihot(records: Sequence[ManifestRecord], concept_to_idx: Dict[str, int]) -> np.ndarray:
    unk_idx = concept_to_idx["<unk>"]
    vocab_set = set(concept_to_idx.keys()) - {"<unk>"}
    mat = np.zeros((len(records), len(concept_to_idx)), dtype=np.float32)
    for i, rec in enumerate(records):
        cap = rec.captions[0] if rec.captions else ""
        cs = extract_concepts(cap, vocab_set=vocab_set)
        if not cs:
            mat[i, unk_idx] = 1.0
        else:
            for c in cs:
                mat[i, concept_to_idx[c]] = 1.0
    return mat


def clean_caption_to_photo_prompt(caption: str) -> str:
    c = " ".join(caption.strip().split()).rstrip(".")
    if not c:
        return "a photo of a natural scene, realistic"
    low = c.lower()
    if low.startswith(("a photo", "photo of", "photograph")):
        return f"{c}, natural lighting, realistic"
    return f"a realistic photograph of {c}, natural lighting"


def load_sketch_at_prefix(
    rec: ManifestRecord,
    data_root: Path,
    resolution: int,
    prefix_fraction: float = 1.0,
) -> Image.Image:
    if prefix_fraction < 0.999 and rec.stroke_path:
        spath = Path(rec.stroke_path)
        if not spath.is_absolute():
            spath = (data_root / spath).resolve()
        if spath.exists():
            sdata = load_stroke_data(spath)
            pref = extract_stroke_prefix(sdata, prefix_fraction=prefix_fraction)
            raw_img = render_strokes_to_image(pref, line_width=2, white_on_black=False)
            sk_img, _, _ = preprocess_sketch(
                raw_img,
                resolution=resolution,
                line_polarity="black_on_white",
                pad_mode="letterbox",
                source_polarity="black_on_white",
            )
            return sk_img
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


class MultiLabelPresenceHead(nn.Module):
    """Level-1 residual prototype head for independent multi-label presence q_psi(y_j=1 | S_k)."""

    def __init__(self, in_dim: int, out_dim: int, proto: torch.Tensor) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        with torch.no_grad():
            self.linear.weight.copy_(proto * 10.0)
            self.linear.bias.fill_(-2.5)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 384),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(384, out_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + 0.5 * self.mlp(x)


def mmr_select_hypotheses(
    sims: np.ndarray,
    bank_embs: np.ndarray,
    num_select: int = 5,
    top_pool: int = 80,
    diversity_lambda: float = 0.65,
    max_pair_sim: float = 0.86,
) -> List[int]:
    """Select M mutually exclusive / semantically distinct candidate scene hypotheses via MMR."""
    pool_idx = np.argsort(-sims)[:top_pool]
    selected: List[int] = []
    for _ in range(num_select):
        best_idx = None
        best_score = -1e9
        for cand in pool_idx:
            ci = int(cand)
            if ci in selected:
                continue
            rel = float(sims[ci])
            if not selected:
                score = rel
            else:
                red = float(np.max(bank_embs[selected] @ bank_embs[ci]))
                if red > max_pair_sim:
                    continue
                score = diversity_lambda * rel - (1.0 - diversity_lambda) * red
            if score > best_score:
                best_score = score
                best_idx = ci
        if best_idx is None:
            # Fallback without hard similarity threshold if pool is tight
            for cand in pool_idx:
                if int(cand) not in selected:
                    best_idx = int(cand)
                    break
        if best_idx is not None:
            selected.append(best_idx)
    return selected


def compute_map(probs: np.ndarray, targets: np.ndarray) -> float:
    """Mean average precision across classes with at least one positive."""
    aps: List[float] = []
    for j in range(targets.shape[1]):
        y = targets[:, j]
        if y.sum() == 0:
            continue
        order = np.argsort(-probs[:, j])
        y_sorted = y[order]
        tp = np.cumsum(y_sorted)
        prec = tp / np.arange(1, len(y_sorted) + 1)
        aps.append(float((prec * y_sorted).sum() / y.sum()))
    return float(np.mean(aps)) if aps else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Train two-level CLIP-L/14@336 scene belief model b_phi(z | S_k).")
    parser.add_argument("--data-root", type=Path, default=Path("data/fs_coco"))
    parser.add_argument("--train-manifest", type=Path, default=Path("artifacts/manifests/fscoco_train.jsonl"))
    parser.add_argument("--dev-manifest", type=Path, default=Path("artifacts/manifests/fscoco_dev.jsonl"))
    parser.add_argument("--eval-manifest", type=Path, default=Path("artifacts/manifests/fscoco_eval_cohort.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/checkpoints/belief_v2"))
    parser.add_argument("--out-manifest-dir", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/manifests_final"))
    parser.add_argument("--model-id", type=str, default="openai/clip-vit-large-patch14-336")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--unfreeze-layers", type=int, default=4)
    parser.add_argument("--num-hypotheses", type=int, default=5)
    parser.add_argument("--min-concept-count", type=int, default=15)
    parser.add_argument("--compute-log", type=Path, default=Path("docs/compute_log.csv"))
    parser.add_argument("--no-compute-log", action="store_true")
    args = parser.parse_args()

    set_deterministic_mode(args.seed, device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_manifest_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    start_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    train_recs = read_manifest(args.train_manifest)
    dev_recs = read_manifest(args.dev_manifest)
    eval_recs = read_manifest(args.eval_manifest)

    # 1. Build expanded vocabulary + legacy 44-class vocabulary strictly from train
    vocab_full = build_vocab(train_recs, min_count=args.min_concept_count, max_concepts=96)
    vocab_44 = build_vocab(train_recs, min_count=25, max_concepts=43)
    c2i = {c: i for i, c in enumerate(vocab_full)}
    print(f"Vocab (expanded train-only): {len(vocab_full)} classes | Legacy-44 subset: {len(vocab_44)} classes", flush=True)

    y_tr_bin = build_multihot(train_recs, c2i)
    y_dv_bin = build_multihot(dev_recs, c2i)
    y_ev_bin = build_multihot(eval_recs, c2i)

    # 2. Load CLIP-L/14@336
    clip_model = CLIPModel.from_pretrained(args.model_id, local_files_only=True).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_id, local_files_only=True)
    img_res = int(getattr(clip_model.config.vision_config, "image_size", 336))
    print(f"Loaded {args.model_id} (image_size={img_res})", flush=True)

    @torch.inference_mode()
    def _encode_texts(texts: Sequence[str], batch_size: int = 256) -> torch.Tensor:
        clip_model.eval()
        out_list: List[torch.Tensor] = []
        for s in range(0, len(texts), batch_size):
            inp = processor(text=list(texts[s : s + batch_size]), return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            feat = clip_model.get_text_features(**inp)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            out_list.append(F.normalize(feat.float(), p=2, dim=-1).cpu())
        return torch.cat(out_list, dim=0)

    # Pre-encode frozen text embeddings for:
    #   (a) concept prototypes, (b) train captions, (c) dev captions, (d) eval captions (ONLY for standalone eval scoring!)
    concept_prompts = [
        "a simple line sketch of a natural scene" if c == "<unk>" else f"a freehand line sketch of a {c}"
        for c in vocab_full
    ]
    concept_text_emb = _encode_texts(concept_prompts)
    train_captions = [r.captions[0] if r.captions else "a natural scene" for r in train_recs]
    dev_captions = [r.captions[0] if r.captions else "a natural scene" for r in dev_recs]
    eval_captions = [r.captions[0] if r.captions else "a natural scene" for r in eval_recs]

    print("Encoding frozen CLIP text embeddings for train/dev/eval captions...", flush=True)
    tr_cap_emb = _encode_texts(train_captions)
    dv_cap_emb = _encode_texts(dev_captions)
    ev_cap_emb = _encode_texts(eval_captions)

    # Deduplicated train caption bank (strictly train-only!) for Level-2 hypothesis pool construction
    seen_caps: set[str] = set()
    bank_indices: List[int] = []
    bank_captions: List[str] = []
    for i, cap in enumerate(train_captions):
        norm = " ".join(cap.lower().strip().split())
        if norm and norm not in seen_caps and len(norm.split()) >= 3:
            seen_caps.add(norm)
            bank_indices.append(i)
            bank_captions.append(cap.strip())
    bank_emb_np = tr_cap_emb[bank_indices].numpy().astype(np.float32)
    print(f"Train-only deduplicated scene hypothesis bank: {len(bank_captions)} unique captions", flush=True)

    # 3. Prepare sketch pixel tensors (full 100% + pre-rendered partial prefixes 25/50/75% for train/dev/eval)
    def _prepare_pv(recs: Sequence[ManifestRecord], prefix_frac: float = 1.0) -> torch.Tensor:
        def _one(r: ManifestRecord) -> Image.Image:
            return load_sketch_at_prefix(r, args.data_root, resolution=img_res, prefix_fraction=prefix_frac)

        chunks: List[torch.Tensor] = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for s in range(0, len(recs), 128):
                imgs = list(pool.map(_one, recs[s : s + 128]))
                pv = processor(images=imgs, return_tensors="pt")["pixel_values"].to(torch.bfloat16)
                chunks.append(pv)
        return torch.cat(chunks, dim=0)

    print("Preparing 100% sketch tensors (train/dev/eval)...", flush=True)
    pv_tr_100 = _prepare_pv(train_recs, 1.0)
    pv_dv_100 = _prepare_pv(dev_recs, 1.0)
    pv_ev_100 = _prepare_pv(eval_recs, 1.0)

    print("Preparing partial-prefix tensors (25%, 50%, 75%) for prefix-augmented training & eval...", flush=True)
    pv_tr_pref = {0.25: _prepare_pv(train_recs, 0.25), 0.50: _prepare_pv(train_recs, 0.50), 0.75: _prepare_pv(train_recs, 0.75), 1.0: pv_tr_100}
    pv_dv_pref = {0.25: _prepare_pv(dev_recs, 0.25), 0.50: _prepare_pv(dev_recs, 0.50), 0.75: _prepare_pv(dev_recs, 0.75), 1.0: pv_dv_100}
    pv_ev_pref = {0.25: _prepare_pv(eval_recs, 0.25), 0.50: _prepare_pv(eval_recs, 0.50), 0.75: _prepare_pv(eval_recs, 0.75), 1.0: pv_ev_100}

    # 4. Freeze text tower & early vision blocks; unfreeze last K vision blocks + visual projection
    for p in clip_model.parameters():
        p.requires_grad_(False)
    n_layers = len(clip_model.vision_model.encoder.layers)
    for layer in clip_model.vision_model.encoder.layers[max(0, n_layers - args.unfreeze_layers) :]:
        for p in layer.parameters():
            p.requires_grad_(True)
    for p in clip_model.vision_model.post_layernorm.parameters():
        p.requires_grad_(True)
    for p in clip_model.visual_projection.parameters():
        p.requires_grad_(True)

    dim = int(concept_text_emb.shape[1])
    l1_head = MultiLabelPresenceHead(dim, len(vocab_full), concept_text_emb.to(device)).to(device)
    # Learnable InfoNCE logit scale initialized to CLIP's scale (~14.3)
    logit_scale = nn.Parameter(torch.tensor(np.log(14.0), dtype=torch.float32, device=device))

    vision_params = [p for p in clip_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": vision_params, "lr": 1.5e-5, "weight_decay": 1e-4},
            {"params": l1_head.parameters(), "lr": 2e-3, "weight_decay": 1e-3},
            {"params": [logit_scale], "lr": 1e-2, "weight_decay": 0.0},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    def _encode_pv(pv: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
            out = clip_model.get_image_features(pixel_values=pv)
            if not isinstance(out, torch.Tensor):
                out = out.pooler_output
        return F.normalize(out.float(), p=2, dim=-1)

    yt_bin_t = torch.from_numpy(y_tr_bin)
    yd_bin_t = torch.from_numpy(y_dv_bin).to(device)
    dv_cap_dev = dv_cap_emb.to(device)

    best_dev_score = float("inf")
    best_vision_state: Optional[Dict[str, torch.Tensor]] = None
    best_head_state: Optional[Dict[str, torch.Tensor]] = None
    best_logit_scale: float = float(logit_scale.exp().item())

    prefix_choices = (0.25, 0.50, 0.75, 1.0)
    rng = np.random.default_rng(args.seed)

    print(f"Training joint Level-1 (BCE) + Level-2 (InfoNCE) CLIP-L/14@336 for {args.epochs} epochs...", flush=True)
    for epoch in range(1, args.epochs + 1):
        clip_model.vision_model.train()
        l1_head.train()
        perm = torch.randperm(len(train_recs))
        tr_infonce_sum, tr_bce_sum, steps = 0.0, 0.0, 0

        for s in range(0, len(train_recs), args.batch_size):
            idx = perm[s : s + args.batch_size]
            # Prefix augmentation: 50% full 100%, 50% random partial prefix in {25%, 50%, 75%}
            if rng.random() < 0.5:
                frac = 1.0
            else:
                frac = float(rng.choice(prefix_choices[:3]))
            xb = pv_tr_pref[frac][idx].to(device=device)
            yb = yt_bin_t[idx].to(device=device)
            tb = tr_cap_emb[idx].to(device=device)

            optimizer.zero_grad()
            img_emb = _encode_pv(xb)
            # Level-1 multi-label BCE
            logits_l1 = l1_head(img_emb)
            loss_bce = F.binary_cross_entropy_with_logits(logits_l1, yb)
            # Level-2 symmetric InfoNCE contrastive sketch-caption loss
            scale = logit_scale.exp().clamp(1.0, 50.0)
            sim_mat = scale * (img_emb @ tb.T)
            labels = torch.arange(img_emb.shape[0], device=device)
            loss_nce = 0.5 * (F.cross_entropy(sim_mat, labels) + F.cross_entropy(sim_mat.T, labels))
            loss = loss_nce + 2.0 * loss_bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vision_params + list(l1_head.parameters()), 1.0)
            optimizer.step()

            tr_infonce_sum += float(loss_nce.item())
            tr_bce_sum += float(loss_bce.item())
            steps += 1
        scheduler.step()

        # Evaluate on dev (both 100% and 50% prefix to select model good across completeness!)
        clip_model.eval()
        l1_head.eval()
        with torch.no_grad():
            dv_embs_100 = torch.cat([_encode_pv(pv_dv_100[s : s + 128].to(device)) for s in range(0, len(dev_recs), 128)], dim=0)
            dv_embs_50 = torch.cat([_encode_pv(pv_dv_pref[0.50][s : s + 128].to(device)) for s in range(0, len(dev_recs), 128)], dim=0)
            dv_logits_l1 = l1_head(dv_embs_100)
            dv_bce = float(F.binary_cross_entropy_with_logits(dv_logits_l1, yd_bin_t).item())
            scale = logit_scale.exp().clamp(1.0, 50.0)
            # Dev caption retrieval NLL (over 1000 dev captions)
            sim_100 = scale * (dv_embs_100 @ dv_cap_dev.T)
            sim_50 = scale * (dv_embs_50 @ dv_cap_dev.T)
            dv_labels = torch.arange(len(dev_recs), device=device)
            dv_nce_100 = float(F.cross_entropy(sim_100, dv_labels).item())
            dv_nce_50 = float(F.cross_entropy(sim_50, dv_labels).item())
            dv_r1 = float((sim_100.argmax(dim=1) == dv_labels).float().mean().item())
            dv_r5 = float((sim_100.topk(5, dim=1).indices == dv_labels[:, None]).any(dim=1).float().mean().item())
            dev_score = 0.5 * (dv_nce_100 + dv_nce_50) + 2.0 * dv_bce

        print(
            f"Epoch {epoch:02d}/{args.epochs} | tr_nce={tr_infonce_sum/steps:.3f} tr_bce={tr_bce_sum/steps:.4f} | "
            f"dev_nce100={dv_nce_100:.3f} dev_nce50={dv_nce_50:.3f} dev_bce={dv_bce:.4f} dev_R@1={dv_r1:.3f} dev_R@5={dv_r5:.3f}",
            flush=True,
        )
        if dev_score < best_dev_score:
            best_dev_score = dev_score
            best_logit_scale = float(scale.item())
            best_head_state = {k: v.detach().cpu().clone() for k, v in l1_head.state_dict().items()}
            best_vision_state = {
                k: v.detach().cpu().clone()
                for k, v in clip_model.state_dict().items()
                if any(k.startswith(p) for p in ("vision_model.", "visual_projection."))
            }

    assert best_vision_state is not None and best_head_state is not None
    l1_head.load_state_dict({k: v.to(device) for k, v in best_head_state.items()})
    clip_model.load_state_dict({**clip_model.state_dict(), **{k: v.to(device) for k, v in best_vision_state.items()}})
    clip_model.eval()
    l1_head.eval()

    @torch.inference_mode()
    def _encode_all(pv_all: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        embs, l1_logs = [], []
        for s in range(0, pv_all.shape[0], 128):
            e = _encode_pv(pv_all[s : s + 128].to(device))
            embs.append(e.cpu().numpy())
            l1_logs.append(l1_head(e).cpu().numpy())
        return np.concatenate(embs, axis=0), np.concatenate(l1_logs, axis=0)

    # 5. Held-out calibration on DEV (strictly separated Level-1 BCE vs Level-2 Categorical NLL)
    dv_emb_100, dv_l1_raw = _encode_all(pv_dv_100)
    ev_emb_100, ev_l1_raw = _encode_all(pv_ev_100)

    # 5a. Level-1 multi-label BCE calibration on dev
    dv_l1_t = torch.from_numpy(dv_l1_raw)
    yd_bin_cpu = torch.from_numpy(y_dv_bin)
    best_t_bce, best_bce_val = 1.0, float("inf")
    for cand_t in np.geomspace(0.25, 4.0, 200):
        val = float(F.binary_cross_entropy_with_logits(dv_l1_t / float(cand_t), yd_bin_cpu).item())
        if val < best_bce_val:
            best_bce_val = val
            best_t_bce = float(cand_t)

    # 5b. Level-2 categorical scene-hypothesis calibration on dev:
    # Build MMR-selected M-hypothesis candidate sets on dev (pooling across 25/50/75/100% prefixes!)
    # and define the ground-truth winning hypothesis inside each candidate set as the one with highest
    # semantic cosine similarity to the dev sample's GT caption (purely on dev, to calibrate T_cat!).
    dv_cand_cos_list: List[np.ndarray] = []
    dv_cand_target_list: List[int] = []
    dv_cap_np = dv_cap_emb.numpy().astype(np.float32)

    for frac in (0.25, 0.50, 0.75, 1.0):
        d_emb, _ = _encode_all(pv_dv_pref[frac])
        sim_bank = d_emb @ bank_emb_np.T  # [1000, N_bank]
        for i in range(len(dev_recs)):
            sel = mmr_select_hypotheses(sim_bank[i], bank_emb_np, num_select=args.num_hypotheses)
            cand_sims = sim_bank[i, sel]  # raw cosine similarities
            # Best-matching candidate to GT caption (only on dev for calibration)
            gt_sims = bank_emb_np[sel] @ dv_cap_np[i]
            target_idx = int(np.argmax(gt_sims))
            dv_cand_cos_list.append(cand_sims)
            dv_cand_target_list.append(target_idx)

    dv_cand_cos = torch.from_numpy(np.stack(dv_cand_cos_list, axis=0)).float()
    dv_cand_tgt = torch.tensor(dv_cand_target_list, dtype=torch.long)

    best_t_cat, best_cat_nll = 0.07, float("inf")
    for cand_t in np.geomspace(0.005, 0.5, 300):
        nll = float(F.cross_entropy(dv_cand_cos / float(cand_t), dv_cand_tgt).item())
        if nll < best_cat_nll:
            best_cat_nll = nll
            best_t_cat = float(cand_t)

    print(
        f"Calibrated on DEV: Level-1 T_bce={best_t_bce:.4f} (BCE={best_bce_val:.4f}) | "
        f"Level-2 T_cat={best_t_cat:.4f} (M={args.num_hypotheses} Cat NLL={best_cat_nll:.4f})",
        flush=True,
    )

    def _eval_l1(logits: np.ndarray, targets: np.ndarray, t: float) -> Dict[str, float]:
        probs = 1.0 / (1.0 + np.exp(-logits / t))
        eps = 1e-7
        p_c = np.clip(probs, eps, 1.0 - eps)
        bce = float(-np.mean(targets * np.log(p_c) + (1.0 - targets) * np.log(1.0 - p_c)))
        brier = float(compute_multilabel_brier(probs, targets).value or 0.0)
        ece = float(compute_ece(probs.ravel(), targets.ravel(), n_bins=10).value or 0.0)
        m_ap = compute_map(probs, targets)
        return {"bce": round(bce, 4), "multilabel_brier": round(brier, 4), "marginal_ece": round(ece, 4), "mAP": round(m_ap, 4)}

    def _eval_l2_and_build_hyps(
        sk_emb: np.ndarray,
        gt_cap_emb_np: np.ndarray,
        t_cat: float,
    ) -> Tuple[Dict[str, Any], List[Dict[str, float]], List[Dict[str, Any]]]:
        sim_bank = sk_emb @ bank_emb_np.T
        nlls, briers, confs, accs, entropies, top1_gt_sims, best_of_m_gt_sims = [], [], [], [], [], [], []
        hyp_dicts: List[Dict[str, float]] = []
        raw_details: List[Dict[str, Any]] = []
        for i in range(sk_emb.shape[0]):
            sel = mmr_select_hypotheses(sim_bank[i], bank_emb_np, num_select=args.num_hypotheses)
            raw_cos = sim_bank[i, sel]
            logits = raw_cos / t_cat
            logits = logits - np.max(logits)
            probs = np.exp(logits)
            probs = probs / probs.sum()

            gt_sims = bank_emb_np[sel] @ gt_cap_emb_np[i]
            target_idx = int(np.argmax(gt_sims))
            top1_idx = int(np.argmax(probs))

            nlls.append(float(compute_categorical_nll(probs, target_idx).value or 0.0))
            briers.append(float(compute_brier_score(probs, target_idx).value or 0.0))
            confs.append(float(probs[top1_idx]))
            accs.append(1.0 if top1_idx == target_idx else 0.0)
            ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / np.log(len(probs)))
            entropies.append(ent)
            top1_gt_sims.append(float(gt_sims[top1_idx]))
            best_of_m_gt_sims.append(float(np.max(gt_sims)))

            h_map: Dict[str, float] = {}
            for idx_b, p_val in zip(sel, probs):
                prompt = clean_caption_to_photo_prompt(bank_captions[idx_b])
                h_map[prompt] = round(float(p_val), 6)
            hyp_dicts.append(h_map)
            raw_details.append({"top1_raw_caption": bank_captions[sel[top1_idx]], "top1_gt_cos": round(float(gt_sims[top1_idx]), 4), "norm_entropy": round(ent, 4)})

        ece = float(compute_ece(confs, accs, n_bins=10).value or 0.0)
        stats = {
            "categorical_nll": round(float(np.mean(nlls)), 4),
            "categorical_brier": round(float(np.mean(briers)), 4),
            "ece_10bin": round(ece, 4),
            "top1_choice_acc": round(float(np.mean(accs)), 4),
            "top1_gt_caption_cos": round(float(np.mean(top1_gt_sims)), 4),
            "oracle_in_pool_gt_caption_cos": round(float(np.mean(best_of_m_gt_sims)), 4),
            "mean_normalized_entropy": round(float(np.mean(entropies)), 4),
        }
        return stats, hyp_dicts, raw_details

    # Evaluate across prefixes 25/50/75/100% on untouched eval_cohort!
    ev_cap_np = ev_cap_emb.numpy().astype(np.float32)
    l1_dev_raw = _eval_l1(dv_l1_raw, y_dv_bin, 1.0)
    l1_dev_cal = _eval_l1(dv_l1_raw, y_dv_bin, best_t_bce)
    l1_ev_raw = _eval_l1(ev_l1_raw, y_ev_bin, 1.0)
    l1_ev_cal = _eval_l1(ev_l1_raw, y_ev_bin, best_t_bce)

    prefix_eval_summary: Dict[str, Any] = {}
    eval_hyps_by_prefix: Dict[float, List[Dict[str, float]]] = {}
    eval_l1_by_prefix: Dict[float, np.ndarray] = {}
    for frac in (0.25, 0.50, 0.75, 1.0):
        e_emb, e_l1 = _encode_all(pv_ev_pref[frac])
        l2_uncal, _, _ = _eval_l2_and_build_hyps(e_emb, ev_cap_np, t_cat=1.0 / best_logit_scale)
        l2_cal, h_dicts, _ = _eval_l2_and_build_hyps(e_emb, ev_cap_np, t_cat=best_t_cat)
        # Also evaluate direct 1-of-200 retrieval R@1/R@5 on eval_cohort
        sim_200 = e_emb @ ev_cap_np.T
        r1 = float(np.mean(np.argmax(sim_200, axis=1) == np.arange(len(eval_recs))))
        r5 = float(np.mean([i in np.argsort(-sim_200[i])[:5] for i in range(len(eval_recs))]))
        prefix_eval_summary[f"{int(frac*100)}pct"] = {
            "l1_calibrated": _eval_l1(e_l1, y_ev_bin, best_t_bce),
            "l2_uncalibrated": l2_uncal,
            "l2_calibrated": l2_cal,
            "eval200_caption_R@1": round(r1, 4),
            "eval200_caption_R@5": round(r5, 4),
        }
        eval_hyps_by_prefix[frac] = h_dicts
        eval_l1_by_prefix[frac] = 1.0 / (1.0 + np.exp(-e_l1 / best_t_bce))

    # 6. Save COMPLETE checkpoint (including fine-tuned vision encoder + train bank!)
    ckpt_path = args.out_dir / "clip_l14_scene_belief_v2.pt"
    torch.save(
        {
            "model_id": args.model_id,
            "image_size": img_res,
            "vocab_full": vocab_full,
            "vocab_44": vocab_44,
            "vision_state_dict": best_vision_state,
            "l1_head_state_dict": best_head_state,
            "logit_scale": best_logit_scale,
            "temperature_bce": best_t_bce,
            "temperature_cat": best_t_cat,
            "bank_captions": bank_captions,
            "bank_embeddings": torch.from_numpy(bank_emb_np).half(),
            "seed": args.seed,
            "train_size": len(train_recs),
            "dev_size": len(dev_recs),
        },
        ckpt_path,
    )

    # 7. Write derived eval manifests for Factorial Ablations:
    #    - S2: CLIP-L/14@336 restricted to legacy 44-class single-noun (isolates ENCODER upgrade alone!)
    #    - S3: CLIP-L/14@336 calibrated compositional scene hypotheses (isolates COMPOSITIONAL HYPOTHESES alone!)
    #    - Plus 25/50/75% prefix manifests for Suite C!
    vocab_44_set = set(vocab_44) - {"<unk>"}
    obj44_idx = [c2i[c] for c in vocab_44 if c != "<unk>" and c not in SCENE_CONCEPTS and c not in BACKGROUND_ONLY_CONCEPTS and c in c2i]
    scene44_idx = [c2i[c] for c in vocab_44 if c != "<unk>" and c in SCENE_CONCEPTS and c in c2i]

    def _build_enriched(recs: Sequence[ManifestRecord], l1_sig: np.ndarray, hyps: List[Dict[str, float]], include_scene_hyps: bool, tag: str) -> List[ManifestRecord]:
        out: List[ManifestRecord] = []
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
            if include_scene_hyps:
                meta["predicted_scene_hypotheses"] = hyps[i]
            else:
                meta.pop("predicted_scene_hypotheses", None)
            meta["belief_model_id"] = tag
            meta["temperature_bce"] = round(best_t_bce, 4)
            meta["temperature_cat"] = round(best_t_cat, 4)
            out.append(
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
        return out

    s2_manifest = args.out_manifest_dir / "fscoco_eval_S2_clip_l14_44noun.jsonl"
    s3_manifest = args.out_manifest_dir / "fscoco_eval_S3_clip_l14_scene_hyps.jsonl"
    write_manifest(_build_enriched(eval_recs, eval_l1_by_prefix[1.0], eval_hyps_by_prefix[1.0], False, "clip_l14_44noun_v2"), s2_manifest)
    write_manifest(_build_enriched(eval_recs, eval_l1_by_prefix[1.0], eval_hyps_by_prefix[1.0], True, "clip_l14_scene_v2"), s3_manifest)

    for frac in (0.25, 0.50, 0.75):
        p_manifest = args.out_manifest_dir / f"fscoco_eval_S3_prefix_{int(frac*100)}pct.jsonl"
        write_manifest(_build_enriched(eval_recs, eval_l1_by_prefix[frac], eval_hyps_by_prefix[frac], True, f"clip_l14_scene_v2_{int(frac*100)}pct"), p_manifest)

    elapsed_s = time.monotonic() - t0
    end_utc = datetime.now(timezone.utc).isoformat()
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if device.startswith("cuda") else 0.0

    report = {
        "belief_model_id": "clip_l14_scene_belief_v2",
        "backbone": args.model_id,
        "vocab_full_size": len(vocab_full),
        "vocab_44_size": len(vocab_44),
        "train_caption_bank_size": len(bank_captions),
        "temperature_bce": round(best_t_bce, 4),
        "temperature_cat": round(best_t_cat, 4),
        "level1_dev_uncalibrated": l1_dev_raw,
        "level1_dev_calibrated": l1_dev_cal,
        "level1_eval_uncalibrated": l1_ev_raw,
        "level1_eval_calibrated": l1_ev_cal,
        "eval_by_prefix": prefix_eval_summary,
        "checkpoint_path": str(ckpt_path),
        "s2_manifest": str(s2_manifest),
        "s3_manifest": str(s3_manifest),
        "elapsed_seconds": round(elapsed_s, 2),
        "peak_vram_mb": peak_vram,
    }
    metrics_path = args.out_dir / "clip_l14_scene_belief_v2_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    if not args.no_compute_log:
        wall_h = elapsed_s / 3600.0
        uses_gpu = device.startswith("cuda")
        append_compute_log(
            log_path=args.compute_log,
            run_id="belief_clip_l14_scene_v2",
            start_utc=start_utc,
            end_utc=end_utc,
            device_type=torch.cuda.get_device_name(0) if uses_gpu else "CPU",
            device_count=1 if uses_gpu else 0,
            wall_hours=wall_h,
            gpu_hours=wall_h if uses_gpu else 0.0,
            rate_usd_per_gpu_hour=0.59 if uses_gpu else 0.0,
            notes=f"CLIP-L/14@336 two-level belief, prefix-aug 25-100%, T_bce={best_t_bce:.3f}, T_cat={best_t_cat:.4f}, peak_vram_mb={peak_vram}",
        )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
