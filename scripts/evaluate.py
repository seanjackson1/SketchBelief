#!/usr/bin/env python3
"""Evaluate generated SketchBelief run outputs and save per-sample + aggregate metrics."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
if os.path.isdir("/data/user_storage/ishaan/sketchbelief/hf_cache"):
    os.environ.setdefault("HF_HOME", "/data/user_storage/ishaan/sketchbelief/hf_cache")

import numpy as np
import torch
import yaml
from PIL import Image

from sketchbelief.data import preprocess_reference_image, preprocess_sketch, read_manifest
from sketchbelief.evaluation import (
    CLIPAlignmentScorer,
    DINOv2FeatureExtractor,
    InceptionV3FeatureExtractor,
    LPIPSScorer,
    MetricValue,
    aggregate_per_sample_metrics,
    compute_brier_score,
    compute_fid,
    compute_jensen_shannon_divergence,
    compute_kid,
    compute_sketch_image_retrieval_similarity,
    compute_structural_edge_metrics,
    compute_within_sketch_diversity,
)
from sketchbelief.utils import append_compute_log


def _metric_to_dict(mv: MetricValue) -> Dict[str, Any]:
    return {"value": mv.value, "status": mv.status, "reason": mv.reason}


def _edge_worker(payload: tuple[Any, Any, int]) -> Dict[str, MetricValue]:
    from sketchbelief.evaluation.metrics import compute_structural_edge_metrics

    sketch_img, generated_img, resolution = payload
    return compute_structural_edge_metrics(sketch_img, generated_img, resolution=resolution)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a SketchBelief generation run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--eval-resolution", type=int, default=512, help="Unified evaluation resolution for Edge/LPIPS parity across SD1.5 and SDXL")
    parser.add_argument("--skip-dinov2", action="store_true", help="Disable DINOv2 loading (fast unit test mode)")
    parser.add_argument("--skip-inception", action="store_true", help="Disable Inception-v3 FID/KID loading")
    parser.add_argument("--allow-download", action="store_true", help="Allow downloading missing eval weights (e.g. Inception-v3)")
    parser.add_argument("--compute-log", type=Path, default=Path("docs/compute_log.csv"))
    parser.add_argument("--no-compute-log", action="store_true")
    args = parser.parse_args()

    run_dir = args.run_dir
    cfg = yaml.safe_load((run_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    run_meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    per_sample_path = eval_dir / "per_sample_metrics.jsonl"
    agg_path = eval_dir / "aggregate_metrics.json"

    metric_names = [
        "structural_edge_f1",
        "structural_edge_recall_tol",
        "structural_chamfer_l1",
        "sketch_image_retrieval_similarity",
        "clip_sketch_image_similarity",
        "clip_similarity",
        "clip_photorealism",
        "dinov2_perceptual_distance",
        "lpips_distance",
        "brier_score",
        "jensen_shannon_divergence",
        "within_sketch_diversity",
    ]

    samples_path = run_dir / "samples.jsonl"
    if run_meta.get("status") == "blocked_missing_assets" or not samples_path.exists():
        agg = aggregate_per_sample_metrics(
            per_sample_rows=[],
            attempted_count=int(run_meta.get("attempted_count", 0)),
            generated_count=0,
            failed_count=int(run_meta.get("failed_count", 0)),
            metric_names=metric_names,
            distribution_metrics={
                "fid": _metric_to_dict(MetricValue(value=None, status="not_applicable", reason="No generated samples (blocked)")),
                "kid": _metric_to_dict(MetricValue(value=None, status="not_applicable", reason="No generated samples (blocked)")),
                "fd_dinov2": _metric_to_dict(MetricValue(value=None, status="not_applicable", reason="No generated samples (blocked)")),
                "kd_dinov2": _metric_to_dict(MetricValue(value=None, status="not_applicable", reason="No generated samples (blocked)")),
            },
        )
        agg["run_id"] = run_meta.get("run_id")
        agg["run_status"] = run_meta.get("status")
        agg["is_synthetic_fixture"] = bool(run_meta.get("is_synthetic_fixture", False))
        agg["blocker_reason"] = run_meta.get("blocker_reason")
        per_sample_path.write_text("", encoding="utf-8")
        agg_path.write_text(json.dumps(agg, indent=2, sort_keys=True), encoding="utf-8")
        print(f"Evaluation recorded blocked run '{agg['run_id']}' (scored=0/{agg['counts']['attempted']})")
        return 2

    start_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()

    device = args.device or str(cfg.get("device", "cuda:0"))
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    resolution = int(args.eval_resolution if args.eval_resolution else cfg.get("resolution", 512))
    data_root = Path(cfg.get("data_root", "."))
    manifest_recs = {r.sample_id: r for r in read_manifest(cfg["manifest_path"])}

    sample_lines = [json.loads(l) for l in samples_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    completed_samples = [s for s in sample_lines if s.get("status") == "completed"]
    failed_samples = [s for s in sample_lines if s.get("status") != "completed"]

    local_only = not args.allow_download
    dino = None if args.skip_dinov2 else DINOv2FeatureExtractor(device=device, local_files_only=local_only)
    dino_ready = bool(dino is not None and dino.is_available())
    inception = None if (args.skip_inception or args.skip_dinov2) else InceptionV3FeatureExtractor(device=device, local_files_only=local_only)
    inception_ready = bool(inception is not None and inception.is_available())
    clip_scorer = CLIPAlignmentScorer(device=device, local_files_only=local_only)
    lpips_scorer = LPIPSScorer(net="alex", device=device, local_files_only=local_only)

    # Batch extract features for generated images, preprocessed sketches (WOB for edges, BOW for natural vision encoders), and reference images
    gen_imgs: List[Image.Image] = []
    sk_imgs: List[Image.Image] = []
    sk_imgs_bow: List[Image.Image] = []
    ref_imgs: List[Optional[Image.Image]] = []
    valid_indices: List[int] = []

    for idx, s in enumerate(completed_samples):
        gpath = Path(s["output_image_path"])
        if not gpath.is_absolute():
            gpath = run_dir / gpath
        if not gpath.exists():
            continue
        gen_imgs.append(Image.open(gpath).convert("RGB"))
        sk_im, _, _ = preprocess_sketch(
            s["sketch_path"],
            resolution=resolution,
            line_polarity=cfg.get("preprocessing", {}).get("line_polarity", "white_on_black"),
            pad_mode=cfg.get("preprocessing", {}).get("pad_mode", "letterbox"),
        )
        sk_im_bow, _, _ = preprocess_sketch(
            s["sketch_path"],
            resolution=resolution,
            line_polarity="black_on_white",
            pad_mode=cfg.get("preprocessing", {}).get("pad_mode", "letterbox"),
        )
        sk_imgs.append(sk_im)
        sk_imgs_bow.append(sk_im_bow)
        rec = manifest_recs.get(s["sample_id"])
        ref_im = None
        if rec and rec.image_path:
            rpath = Path(rec.image_path)
            if not rpath.is_absolute():
                rpath = (data_root / rpath).resolve()
            if rpath.exists():
                ref_im, _, _ = preprocess_reference_image(rpath, resolution=resolution)
        ref_imgs.append(ref_im)
        valid_indices.append(idx)

    def _l2_norm(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)

    gen_feats_raw = dino.extract(gen_imgs, normalize=False) if (dino_ready and dino is not None and gen_imgs) else None
    gen_feats = _l2_norm(gen_feats_raw) if gen_feats_raw is not None else None
    unique_sk_pairs: Dict[str, Image.Image] = {}
    unique_ref_pairs: Dict[str, Image.Image] = {}
    for pos, s_idx in enumerate(valid_indices):
        sid = completed_samples[s_idx]["sample_id"]
        if sid not in unique_sk_pairs:
            unique_sk_pairs[sid] = sk_imgs_bow[pos]
        if ref_imgs[pos] is not None and sid not in unique_ref_pairs:
            unique_ref_pairs[sid] = ref_imgs[pos]  # type: ignore[assignment]
    sk_feat_map: Dict[str, np.ndarray] = {}
    if dino_ready and dino is not None and unique_sk_pairs:
        s_keys = sorted(unique_sk_pairs.keys())
        sf = dino.extract([unique_sk_pairs[k] for k in s_keys], normalize=True)
        for k, feat in zip(s_keys, sf):
            sk_feat_map[k] = feat
    ref_feat_raw_map: Dict[str, np.ndarray] = {}
    ref_feat_map: Dict[str, np.ndarray] = {}
    if dino_ready and dino is not None and unique_ref_pairs:
        keys = sorted(unique_ref_pairs.keys())
        rf_raw = dino.extract([unique_ref_pairs[k] for k in keys], normalize=False)
        rf_norm = _l2_norm(rf_raw)
        for k, f_raw, f_norm in zip(keys, rf_raw, rf_norm):
            ref_feat_raw_map[k] = f_raw
            ref_feat_map[k] = f_norm

    # Group embeddings by sample_id for multi-seed diversity
    emb_by_sketch: Dict[str, List[np.ndarray]] = defaultdict(list)
    if gen_feats is not None:
        for pos, s_idx in enumerate(valid_indices):
            sid = completed_samples[s_idx]["sample_id"]
            emb_by_sketch[sid].append(gen_feats[pos])

    diversity_by_sketch: Dict[str, MetricValue] = {}
    for sid, embs in emb_by_sketch.items():
        if len(embs) >= 2:
            diversity_by_sketch[sid] = compute_within_sketch_diversity(np.stack(embs, axis=0))
        else:
            diversity_by_sketch[sid] = MetricValue(
                value=None, status="not_applicable", reason="Single seed only (requires >= 2 seeds)"
            )

    ref_captions = []
    for s_idx in valid_indices:
        rec = manifest_recs.get(str(completed_samples[s_idx]["sample_id"]))
        ref_captions.append(rec.captions[0] if (rec and rec.captions) else None)
    import multiprocessing as mp

    edge_workers = min(16, max(1, len(gen_imgs)))
    with mp.get_context("spawn").Pool(processes=edge_workers) as pool:
        struct_list = pool.map(
            _edge_worker,
            [(sk_imgs[i], gen_imgs[i], resolution) for i in range(len(gen_imgs))],
            chunksize=8,
        )
    clip_text, clip_pair, clip_photo = clip_scorer.score_many(gen_imgs, ref_captions, sk_imgs_bow)
    lpips_list = lpips_scorer.score_many(gen_imgs, ref_imgs, (resolution, resolution))

    per_sample_rows: List[Dict[str, Any]] = []
    for pos, s_idx in enumerate(valid_indices):
        s = completed_samples[s_idx]
        sid = str(s["sample_id"])
        rec = manifest_recs.get(sid)

        struct_res = struct_list[pos]
        clip_res = clip_text[pos]
        clip_sk_res = clip_pair[pos]
        photo_res = clip_photo[pos]

        if gen_feats is not None and sid in sk_feat_map:
            retrieval_res = compute_sketch_image_retrieval_similarity(sk_feat_map[sid], gen_feats[pos])
        else:
            retrieval_res = MetricValue(value=None, status="not_applicable", reason="DINOv2 unavailable")

        if gen_feats is not None and sid in ref_feat_map:
            cos = float(np.dot(gen_feats[pos], ref_feat_map[sid]))
            dino_dist = MetricValue(value=max(0.0, 1.0 - cos), status="ok")
        else:
            reason = "Reference image missing" if sid not in ref_feat_map else "DINOv2 unavailable"
            dino_dist = MetricValue(value=None, status="not_applicable", reason=reason)

        lpips_res = lpips_list[pos]

        # Calibration & semantic coverage metrics if concept probabilities + human distribution exist
        brier_res = MetricValue(
            value=None,
            status="not_applicable",
            reason="No matched human interpretation distribution for scene sample",
        )
        jsd_res = MetricValue(
            value=None,
            status="not_applicable",
            reason="No repeated human interpretation labels for JSD coverage",
        )
        if rec and isinstance(rec.metadata.get("human_response_dist"), dict) and isinstance(
            rec.metadata.get("predicted_concept_probs"), dict
        ):
            p_map = rec.metadata["predicted_concept_probs"]
            y_map = rec.metadata["human_response_dist"]
            keys = sorted(set(p_map) | set(y_map))
            p_vec = [float(p_map.get(k, 0.0)) for k in keys]
            y_vec = [float(y_map.get(k, 0.0)) for k in keys]
            brier_res = compute_brier_score(p_vec, y_vec)
            jsd_res = compute_jensen_shannon_divergence(p_vec, y_vec)

        div_res = diversity_by_sketch.get(
            sid, MetricValue(value=None, status="not_applicable", reason="Embeddings unavailable")
        )

        row = {
            "sample_id": sid,
            "group_id": s.get("group_id"),
            "dataset": s.get("dataset"),
            "split": s.get("split"),
            "seed_idx": int(s.get("seed_idx", 0)),
            "seed": int(s.get("seed", 0)),
            "variant": str(cfg.get("guidance", {}).get("variant", "B0")),
            "status": "scored",
            "metrics": {
                "structural_edge_f1": _metric_to_dict(struct_res["structural_edge_f1"]),
                "structural_edge_recall_tol": _metric_to_dict(struct_res["structural_edge_recall_tol"]),
                "structural_chamfer_l1": _metric_to_dict(struct_res["structural_chamfer_l1"]),
                "sketch_image_retrieval_similarity": _metric_to_dict(retrieval_res),
                "clip_sketch_image_similarity": _metric_to_dict(clip_sk_res),
                "clip_similarity": _metric_to_dict(clip_res),
                "clip_photorealism": _metric_to_dict(photo_res),
                "dinov2_perceptual_distance": _metric_to_dict(dino_dist),
                "lpips_distance": _metric_to_dict(lpips_res),
                "brier_score": _metric_to_dict(brier_res),
                "jensen_shannon_divergence": _metric_to_dict(jsd_res),
                "within_sketch_diversity": _metric_to_dict(div_res),
            },
        }
        per_sample_rows.append(row)

    # Distribution-level metrics:
    # 1) Standard Inception-v3 FID & KID (unnormalized 2048-d pool3 features, comparable to SOTA)
    if inception_ready and inception is not None and gen_imgs and unique_ref_pairs:
        inc_gen = inception.extract(gen_imgs)
        r_keys = sorted(unique_ref_pairs.keys())
        inc_ref = inception.extract([unique_ref_pairs[k] for k in r_keys])
        fid_res = compute_fid(inc_ref, inc_gen, min_samples=50)
        kid_res = compute_kid(inc_ref, inc_gen, min_samples=20)
    else:
        inc_reason = (
            "Inception-v3 disabled or unavailable"
            if not inception_ready
            else "Generated or reference images missing"
        )
        fid_res = MetricValue(value=None, status="not_applicable", reason=inc_reason)
        kid_res = MetricValue(value=None, status="not_applicable", reason=inc_reason)

    # 2) Properly named unnormalized DINOv2-Large Frechet/Kernel Distance (Stein et al., NeurIPS 2023)
    if gen_feats_raw is not None and ref_feat_raw_map:
        ref_raw_arr = np.stack([ref_feat_raw_map[k] for k in sorted(ref_feat_raw_map.keys())], axis=0)
        fd_dino_res = compute_fid(ref_raw_arr, gen_feats_raw, min_samples=50)
        kd_dino_res = compute_kid(ref_raw_arr, gen_feats_raw, min_samples=20)
    else:
        fd_dino_res = MetricValue(value=None, status="not_applicable", reason="DINOv2 embeddings or reference images missing")
        kd_dino_res = MetricValue(value=None, status="not_applicable", reason="DINOv2 embeddings or reference images missing")

    with per_sample_path.open("w", encoding="utf-8") as f:
        for row in per_sample_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    agg = aggregate_per_sample_metrics(
        per_sample_rows=per_sample_rows,
        attempted_count=int(run_meta.get("attempted_count", len(sample_lines))),
        generated_count=len(completed_samples),
        failed_count=len(failed_samples),
        metric_names=metric_names,
        distribution_metrics={
            "fid": _metric_to_dict(fid_res),
            "kid": _metric_to_dict(kid_res),
            "fd_dinov2": _metric_to_dict(fd_dino_res),
            "kd_dinov2": _metric_to_dict(kd_dino_res),
        },
        n_bootstrap=1000,
        seed=42,
    )
    agg["run_id"] = run_meta.get("run_id")
    agg["run_status"] = run_meta.get("status")
    agg["is_synthetic_fixture"] = bool(run_meta.get("is_synthetic_fixture", False))
    agg["variant"] = str(cfg.get("guidance", {}).get("variant", "B0"))
    agg["eval_protocol_version"] = "v2_final_inception_and_unnorm_dinov2"
    agg["sketch_retrieval_polarity"] = "black_on_white"
    agg["inception_backend_used"] = "torchvision/inception_v3_imagenet1k_v1" if inception_ready else "unavailable"
    agg["dinov2_backend_used"] = "facebook/dinov2-large" if dino_ready else "unavailable"
    agg["clip_backend_used"] = clip_scorer.model_id if clip_scorer.is_available() else "unavailable_offline"
    agg["lpips_backend_used"] = "lpips_alex" if lpips_scorer.is_available() else "unavailable_offline"

    agg_path.write_text(json.dumps(agg, indent=2, sort_keys=True), encoding="utf-8")

    end_utc = datetime.now(timezone.utc).isoformat()
    wall_h = max(0.0, time.monotonic() - t0) / 3600.0
    uses_gpu = dino_ready and str(device).startswith("cuda") and torch.cuda.is_available()
    if not args.no_compute_log:
        append_compute_log(
            log_path=args.compute_log,
            run_id=f"{agg['run_id']}_eval",
            start_utc=start_utc,
            end_utc=end_utc,
            device_type=torch.cuda.get_device_name(0) if uses_gpu else "CPU",
            device_count=1 if uses_gpu else 0,
            wall_hours=wall_h,
            gpu_hours=wall_h if uses_gpu else 0.0,
            rate_usd_per_gpu_hour=0.59 if uses_gpu else 0.0,
            notes=f"scored={agg['counts']['scored']}, dinov2={dino_ready}, synthetic={agg['is_synthetic_fixture']}",
        )

    print(json.dumps(agg["counts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
