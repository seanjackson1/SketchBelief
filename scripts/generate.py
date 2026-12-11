#!/usr/bin/env python3
"""Resumable generation runner for baseline ControlNet and SketchBelief variants."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
if os.path.isdir("/data/user_storage/ishaan/sketchbelief/hf_cache"):
    os.environ.setdefault("HF_HOME", "/data/user_storage/ishaan/sketchbelief/hf_cache")

import torch
import yaml

import numpy as np

from sketchbelief.beliefs import CategoricalBelief, SpatialConfidenceMap
from sketchbelief.beliefs.regions import assemble_token_ids, roll_assignment
from sketchbelief.data import (
    ManifestRecord,
    compute_manifest_hashes,
    preprocess_sketch,
    read_manifest,
)
from sketchbelief.models import (
    ControlNetBaselineAdapter,
    ControlNetGuidanceHook,
    ControlNetSDXLAdapter,
    GuidanceSchedule,
    ModelAssetUnavailableError,
    PyTorchCudaDiagnosticGenerator,
)
from sketchbelief.models.belief_guidance import MIXTURE_MODES, belief_spec_from_record
from sketchbelief.models.spatial_gate import SpatialGateNet, load_spatial_gate
from sketchbelief.models.conditional_gate import ConditionalMultiScaleGate, load_conditional_gate
from sketchbelief.utils import (
    ConfigConflictError,
    RunManager,
    append_compute_log,
    derive_sample_seed,
    set_deterministic_mode,
)


def _resolve_prompt_and_belief(
    rec: ManifestRecord,
    cfg: Dict[str, Any],
    sample_seed: int,
    seed_idx: int = 0,
    seeds_per_sketch: int = 1,
) -> tuple[str, Optional[Dict[str, Any]]]:
    """Enforce strict prompt regime without target caption leakage.

    Supports:
    - `empty`, `generic_template`, `oracle_caption`
    - `predicted_belief`: legacy object/scene belief or full scene-hypothesis belief
      (`predicted_scene_hypotheses`), with `belief_sampling_mode` in:
        - `map`: deterministic MAP hypothesis (recommended for single-image M=1 quality)
        - `sample` (iid): independent categorical sampling per seed
        - `stratified`: systematic inverse-CDF sampling across M seeds (matched-budget coverage)
        - `shuffle_weights`: permutes belief probabilities across hypotheses (preserves entropy H)
        - `mixture`, `map_cold`, `shuffle_scores`, `uniform`, `constant_hot`:
          annealed noise-space mixture. These modes read `predicted_scene_scores`
          (raw cosines), not the calibrated probabilities.
    """
    regime = str(cfg.get("prompt_regime", "generic_template"))
    if regime == "empty":
        return "", None
    if regime == "generic_template":
        return str(cfg.get("prompt_template", "a photorealistic scene")), None
    if regime == "oracle_caption":
        if not rec.captions:
            return str(cfg.get("prompt_template", "a photorealistic scene")), {"oracle_missing": True}
        return rec.captions[0], {"is_oracle_conditioning": True}
    if regime == "predicted_belief":
        g_cfg = cfg.get("guidance", {})
        sampling_mode = str(g_cfg.get("belief_sampling_mode", "sample")).lower()
        temp = float(g_cfg.get("belief_temperature", 1.0))
        top_k = int(g_cfg.get("belief_top_k", 0))
        ood_prompt = str(cfg.get("fallback_prompt", "a photo, natural lighting, realistic"))

        if sampling_mode in MIXTURE_MODES:
            raw_scores = rec.metadata.get("predicted_scene_scores")
            if not isinstance(raw_scores, dict) or not raw_scores:
                raise ValueError(
                    f"{rec.sample_id} is missing predicted_scene_scores. "
                    "Re-run scripts/predict_scene_belief.py before mixture sampling."
                )
            prompts = [str(key) for key in raw_scores.keys()]
            score_vals = [float(raw_scores[key]) for key in prompts]
            map_i = int(np.argmax(np.asarray(score_vals, dtype=np.float64)))
            prompt = prompts[map_i]
            scene_hyps = rec.metadata.get("predicted_scene_hypotheses")
            entropy = None
            norm_entropy = 0.5
            if isinstance(scene_hyps, dict) and scene_hyps:
                calibrated = CategoricalBelief.from_probs(
                    {str(key): float(value) for key, value in scene_hyps.items()},
                    normalize=True,
                    provenance="scene_hypothesis_belief",
                )
                entropy = calibrated.entropy()
                norm_entropy = calibrated.normalized_entropy()
            return prompt, {
                "sampled_concept": prompt,
                "sampled_prob": None,
                "sampling_mode": sampling_mode,
                "belief_level": "scene_hypothesis",
                "prompts": prompts,
                "scores": score_vals,
                "entropy_nats": entropy,
                "normalized_entropy": norm_entropy,
            }

        # Prefer full coherent scene hypotheses when attached (Level-2 belief b_phi(z | S_k))
        scene_hyps = rec.metadata.get("predicted_scene_hypotheses")
        if isinstance(scene_hyps, dict) and scene_hyps:
            raw_h = dict(scene_hyps)
            if top_k > 0 and len(raw_h) > top_k:
                raw_h = dict(sorted(raw_h.items(), key=lambda kv: -float(kv[1]))[:top_k])
            belief = CategoricalBelief.from_probs(raw_h, normalize=True, provenance="scene_hypothesis_belief")
            if abs(temp - 1.0) > 1e-6:
                belief = belief.temperature_scale(temp)
            if sampling_mode == "shuffle_weights":
                belief = belief.shuffle_weights(sample_seed)
                hyp, prob = belief.sample_concept(sample_seed)
            elif sampling_mode == "map":
                hyp, prob = belief.map_concept()
            elif sampling_mode == "stratified":
                order = np.argsort(-belief.probs, kind="stable")
                cdf = np.cumsum(belief.probs[order])
                u = (float(seed_idx) + 0.5) / float(max(seeds_per_sketch, 1))
                pos = int(np.searchsorted(cdf, u, side="right"))
                pos = min(pos, len(order) - 1)
                idx = int(order[pos])
                hyp, prob = belief.concepts[idx], float(belief.probs[idx])
            else:
                hyp, prob = belief.sample_concept(sample_seed)

            prompt = ood_prompt if hyp.strip() in {"<unk>", "ood", "unknown", ""} else hyp
            return prompt, {
                "sampled_concept": hyp,
                "sampled_prob": prob,
                "sampling_mode": sampling_mode,
                "belief_level": "scene_hypothesis",
                "entropy_nats": belief.entropy(),
                "normalized_entropy": belief.normalized_entropy(),
            }

        # Fallback to object/scene concept probabilities (never reading rec.captions)
        obj_probs = rec.metadata.get("predicted_object_probs")
        scene_probs = rec.metadata.get("predicted_scene_probs")
        raw_probs = obj_probs if (isinstance(obj_probs, dict) and obj_probs) else rec.metadata.get("predicted_concept_probs")
        if raw_probs is None and cfg.get("is_synthetic_fixture", False):
            raw_probs = rec.metadata.get("oracle_concept_probs")
        if isinstance(raw_probs, dict) and raw_probs:
            if top_k > 0 and len(raw_probs) > top_k:
                sorted_items = sorted(raw_probs.items(), key=lambda kv: -float(kv[1]))[:top_k]
                raw_probs = dict(sorted_items)
            belief = CategoricalBelief.from_probs(raw_probs, normalize=True, provenance="predicted_belief")
            if abs(temp - 1.0) > 1e-6:
                belief = belief.temperature_scale(temp)
            if sampling_mode == "shuffle_weights":
                belief = belief.shuffle_weights(sample_seed)
                concept, prob = belief.sample_concept(sample_seed)
            elif sampling_mode == "map":
                concept, prob = belief.map_concept()
            elif sampling_mode == "stratified":
                order = np.argsort(-belief.probs, kind="stable")
                cdf = np.cumsum(belief.probs[order])
                u = (float(seed_idx) + 0.5) / float(max(seeds_per_sketch, 1))
                pos = int(np.searchsorted(cdf, u, side="right"))
                pos = min(pos, len(order) - 1)
                idx = int(order[pos])
                concept, prob = belief.concepts[idx], float(belief.probs[idx])
            else:
                concept, prob = belief.sample_concept(sample_seed)
            scene_map = None
            if isinstance(scene_probs, dict) and scene_probs:
                scene_map = max(scene_probs.items(), key=lambda kv: float(kv[1]))[0]
            tmpl = str(cfg.get("prompt_template", "a photo of {concept}, natural lighting, 35mm, realistic"))
            if "{object}" in tmpl and "{scene}" in tmpl:
                if scene_map:
                    prompt = tmpl.format(object=concept, scene=scene_map)
                else:
                    prompt = f"a photo of a {concept}, natural lighting, 35mm, realistic"
            else:
                prompt = belief.concept_to_prompt(concept, template=tmpl, ood_prompt=ood_prompt)
            return prompt, {
                "sampled_concept": concept,
                "sampled_prob": prob,
                "sampling_mode": sampling_mode,
                "belief_level": "object_concept",
                "scene_context": scene_map,
                "entropy_nats": belief.entropy(),
                "normalized_entropy": belief.normalized_entropy(),
            }
        # Fallback to generic prompt when no sketch classifier belief is available
        return ood_prompt, {"belief_fallback": True}

    raise ValueError(f"Unsupported prompt_regime: {regime}")


class ConditionalGateHook(ControlNetGuidanceHook):
    """Wraps ConditionalMultiScaleGate inside the ControlNetGuidanceHook interface for SD1.5/SDXL."""

    def __init__(
        self,
        gate_model: ConditionalMultiScaleGate,
        sketch_wob: torch.Tensor,
        text_pooled: Optional[torch.Tensor],
        norm_entropy: Optional[torch.Tensor],
        base_scale: float = 1.0,
        falsification: str = "none",
        shuffle_seed: int = 42,
    ) -> None:
        super().__init__(schedule=GuidanceSchedule(schedule_type="fixed", base_scale=base_scale))
        self.gate_model = gate_model
        self.sketch_wob = sketch_wob
        self.text_pooled = text_pooled
        self.norm_entropy = norm_entropy
        self.base_scale = float(base_scale)
        self.falsification = falsification
        self.shuffle_seed = int(shuffle_seed)

    def modulate_residuals(
        self,
        down_block_res_samples: Sequence[torch.Tensor],
        mid_block_res_sample: torch.Tensor,
        timestep: float | int | torch.Tensor,
        is_cfg_doubled: bool = True,
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        t_val = float(timestep.item() if isinstance(timestep, torch.Tensor) else timestep)
        t_tensor = torch.tensor([t_val], device=mid_block_res_sample.device, dtype=torch.float32)
        mod_down, mod_mid, stats = self.gate_model.modulate(
            sketch_wob=self.sketch_wob.to(device=mid_block_res_sample.device),
            down_residuals=down_block_res_samples,
            mid_residual=mid_block_res_sample,
            timestep=t_tensor,
            text_pooled=self.text_pooled.to(device=mid_block_res_sample.device) if self.text_pooled is not None else None,
            norm_entropy=self.norm_entropy.to(device=mid_block_res_sample.device) if self.norm_entropy is not None else None,
            is_cfg_doubled=is_cfg_doubled,
            base_scale=self.base_scale,
            falsification=self.falsification,  # type: ignore[arg-type]
            shuffle_seed=self.shuffle_seed,
        )
        self.step_logs.append(
            {
                "timestep": t_val,
                "progress": self.schedule.progress_at(timestep),
                "lambda_t": self.base_scale,
                "confidence": stats,
            }
        )
        return mod_down, mod_mid


def _build_guidance_hook(
    cfg: Dict[str, Any],
    sketch_tensor: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    spatial_gate_model: Optional[SpatialGateNet] = None,
    conditional_gate_model: Optional[ConditionalMultiScaleGate] = None,
    text_pooled: Optional[torch.Tensor] = None,
    norm_entropy: Optional[float] = None,
    sample_seed: int = 42,
) -> Optional[ControlNetGuidanceHook]:
    g_cfg = cfg.get("guidance", {})
    sched_type = str(g_cfg.get("schedule_type", "fixed"))
    spatial_gating = bool(g_cfg.get("spatial_gating", False))
    base_scale = float(g_cfg.get("base_scale", cfg.get("controlnet_conditioning_scale", 1.0)))
    conf_mode = str(g_cfg.get("confidence_mode", "all_ones"))
    if conf_mode == "conditional_gate":
        if conditional_gate_model is None:
            raise RuntimeError("confidence_mode='conditional_gate' requires a loaded conditional_gate_model")
        ent_t = torch.tensor([float(norm_entropy if norm_entropy is not None else 0.5)], dtype=torch.float32)
        return ConditionalGateHook(
            gate_model=conditional_gate_model,
            sketch_wob=sketch_tensor.unsqueeze(0),
            text_pooled=text_pooled,
            norm_entropy=ent_t,
            base_scale=base_scale,
            falsification=str(g_cfg.get("gate_falsification", "none")),
            shuffle_seed=sample_seed,
        )
    if not spatial_gating and sched_type == "fixed" and abs(base_scale - float(cfg.get("controlnet_conditioning_scale", 1.0))) < 1e-9:
        return None

    schedule = GuidanceSchedule(
        schedule_type=sched_type,  # type: ignore[arg-type]
        base_scale=base_scale,
        min_scale=float(g_cfg.get("min_scale", 0.25)),
        cutoff_fraction=float(g_cfg.get("cutoff_fraction", 0.6)),
    )
    conf_mode = str(g_cfg.get("confidence_mode", "all_ones"))
    conf_map: Optional[SpatialConfidenceMap] = None
    if spatial_gating or conf_mode != "all_ones":
        if conf_mode == "all_ones":
            conf_map = SpatialConfidenceMap.all_ones(
                1, sketch_tensor.shape[-2], sketch_tensor.shape[-1], device=device, dtype=dtype
            )
        elif conf_mode == "all_zeros":
            conf_map = SpatialConfidenceMap.all_zeros(
                1, sketch_tensor.shape[-2], sketch_tensor.shape[-1], device=device, dtype=dtype
            )
        elif conf_mode == "stroke_distance_heuristic":
            conf_map = SpatialConfidenceMap.from_sketch_distance(
                sketch_tensor.unsqueeze(0).to(device=device, dtype=dtype),
                sigma_px=float(g_cfg.get("sigma_px", 24.0)),
                c_min=float(g_cfg.get("c_min", 0.15)),
                line_polarity=str(cfg.get("preprocessing", {}).get("line_polarity", "white_on_black")),
            )
        elif conf_mode == "learned_spatial_gate":
            if spatial_gate_model is None:
                raise RuntimeError("confidence_mode='learned_spatial_gate' requires a loaded spatial_gate_model")
            conf_t = spatial_gate_model.predict_confidence(
                sketch_tensor.unsqueeze(0).to(device=device, dtype=torch.float32),
                c_min=float(g_cfg.get("c_min", 0.15)),
                off_stroke_default=float(g_cfg.get("off_stroke_default", 0.5)),
            ).to(dtype=dtype)
            conf_map = SpatialConfidenceMap(
                tensor=conf_t,
                provenance="learned_spatial_gate",
                metadata={"c_min": float(g_cfg.get("c_min", 0.15))},
            )
        else:
            raise ValueError(f"Unsupported confidence_mode: {conf_mode}")

    return ControlNetGuidanceHook(schedule=schedule, confidence_map=conf_map)


def _build_adapter(cfg: Dict[str, Any]) -> Any:
    backend = str(cfg.get("backend", "diffusers_controlnet"))
    if backend == "diffusers_controlnet":
        return ControlNetBaselineAdapter(
            base_model_id=str(cfg.get("base_model_id", "stable-diffusion-v1-5/stable-diffusion-v1-5")),
            controlnet_id=str(cfg.get("controlnet_id", "lllyasviel/control_v11p_sd15_scribble")),
            base_revision=str(cfg.get("base_revision", "main")),
            controlnet_revision=str(cfg.get("controlnet_revision", "main")),
            device=str(cfg.get("device", "cuda:0")),
            dtype=str(cfg.get("dtype", "float16")),
            scheduler_name=str(cfg.get("scheduler", "unipc")),
            local_files_only=bool(cfg.get("local_files_only", True)),
        )
    if backend == "diffusers_controlnet_sdxl":
        return ControlNetSDXLAdapter(
            base_model_id=str(cfg.get("base_model_id", "stabilityai/stable-diffusion-xl-base-1.0")),
            controlnet_id=str(cfg.get("controlnet_id", "xinsir/controlnet-scribble-sdxl-1.0")),
            base_revision=str(cfg.get("base_revision", "main")),
            controlnet_revision=str(cfg.get("controlnet_revision", "main")),
            variant=cfg.get("variant", "fp16"),
            device=str(cfg.get("device", "cuda:0")),
            dtype=str(cfg.get("dtype", "bfloat16")),
            scheduler_name=str(cfg.get("scheduler", "euler")),
            local_files_only=bool(cfg.get("local_files_only", True)),
        )
    if backend == "diagnostic_synthetic":
        return PyTorchCudaDiagnosticGenerator(
            device=str(cfg.get("device", "cuda:0")),
            dtype=str(cfg.get("dtype", "float32")),
        )
    raise ValueError(f"Unsupported generator backend: {backend}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SketchBelief image generation.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", type=str, default=None, help="Optional runtime CUDA device override (e.g. cuda:4)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compute-log", type=Path, default=Path("docs/compute_log.csv"))
    parser.add_argument("--no-compute-log", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_dir = Path(cfg["output_dir"])
    run_manager = RunManager(run_dir=run_dir, config=cfg)
    try:
        run_manager.initialize(overwrite=args.overwrite)
    except ConfigConflictError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    runtime_cfg = dict(cfg)
    if args.device:
        runtime_cfg["device"] = args.device
    adapter = _build_adapter(runtime_cfg)
    model_info = adapter.model_info()
    manifest_path = Path(cfg["manifest_path"])
    seeds_per_sketch = int(cfg.get("seeds_per_sketch", 1))
    expected_cohort = int(cfg.get("expected_cohort_size", 0))

    if not manifest_path.exists():
        expected_attempts = expected_cohort * seeds_per_sketch if expected_cohort > 0 else 0
        run_manager.attempted_count = expected_attempts
        run_manager.failed_count = expected_attempts
        err_msg = f"Input manifest not found: {manifest_path}"
        run_manager.record_error({"stage": "load_manifest", "error": err_msg})
        meta = run_manager.finalize(
            status="blocked_missing_assets",
            model_info=model_info,
            extra={"blocker_reason": err_msg},
        )
        print(f"BLOCKED: {err_msg} (metadata saved to {run_manager.metadata_path})")
        return 2

    manifest_hashes = compute_manifest_hashes(manifest_path)
    records = read_manifest(manifest_path)
    guidance_cfg = cfg.get("guidance", {})
    sampling_mode = str(guidance_cfg.get("belief_sampling_mode", "")).lower()
    if sampling_mode in MIXTURE_MODES:
        missing_scores = [
            rec.sample_id
            for rec in records
            if not isinstance(rec.metadata.get("predicted_scene_scores"), dict)
            or not rec.metadata.get("predicted_scene_scores")
        ]
        if missing_scores:
            err_msg = (
                f"{len(missing_scores)} records are missing predicted_scene_scores "
                f"(first: {missing_scores[0]}). Re-run scripts/predict_scene_belief.py."
            )
            run_manager.record_error({"stage": "belief_scores", "error": err_msg})
            run_manager.finalize(
                status="blocked_missing_assets",
                manifest_hashes=manifest_hashes,
                model_info=model_info,
                extra={"blocker_reason": err_msg},
            )
            print(f"BLOCKED: {err_msg}", file=sys.stderr)
            return 2
    region_rows: Optional[Dict[str, Any]] = None
    region_masks: Dict[str, Any] = {}
    if guidance_cfg.get("regional_binding"):
        cache_path = Path(guidance_cfg["region_cache"])
        mask_path = Path(guidance_cfg["region_masks"])
        region_rows = {}
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                region_rows[str(row["sample_id"])] = row
        with np.load(mask_path) as bundle:
            region_masks = {key: bundle[key] for key in bundle.files}
    data_root = Path(cfg.get("data_root", "."))
    global_seed = int(cfg.get("global_seed", 42))
    prep_cfg = cfg.get("preprocessing", {})

    if hasattr(adapter, "_ensure_loaded"):
        try:
            adapter._ensure_loaded()
        except ModelAssetUnavailableError as exc:
            total_attempts = len(records) * seeds_per_sketch
            run_manager.attempted_count = total_attempts
            run_manager.failed_count = total_attempts
            run_manager.record_error({"stage": "load_model", "error": str(exc)})
            run_manager.finalize(
                status="blocked_missing_assets",
                manifest_hashes=manifest_hashes,
                model_info=model_info,
                extra={"blocker_reason": str(exc)},
            )
            print(f"BLOCKED: {exc}")
            return 2

    dtype_map = {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map.get(str(cfg.get("dtype", "float32")).lower(), torch.float32)
    actual_device = getattr(adapter, "device", str(cfg.get("device", "cpu")))

    spatial_gate_model: Optional[SpatialGateNet] = None
    if str(cfg.get("guidance", {}).get("confidence_mode", "")) == "learned_spatial_gate":
        gate_ckpt = Path(cfg.get("guidance", {}).get("spatial_gate_ckpt", "artifacts/spatial_gate/fscoco_spatial_gate_v1.pt"))
        if not gate_ckpt.exists():
            print(f"ERROR: spatial_gate_ckpt not found: {gate_ckpt}", file=sys.stderr)
            return 2
        spatial_gate_model, _ = load_spatial_gate(gate_ckpt, device=actual_device)

    conditional_gate_model: Optional[ConditionalMultiScaleGate] = None
    if str(cfg.get("guidance", {}).get("confidence_mode", "")) == "conditional_gate":
        cgate_ckpt = Path(cfg.get("guidance", {}).get("conditional_gate_ckpt", ""))
        if not cgate_ckpt.exists():
            print(f"ERROR: conditional_gate_ckpt not found: {cgate_ckpt}", file=sys.stderr)
            return 2
        conditional_gate_model, _ = load_conditional_gate(cgate_ckpt, device=actual_device)

    for rec in records:
        sk_path = Path(rec.sketch_path)
        if not sk_path.is_absolute():
            sk_path = (data_root / sk_path).resolve()

        for seed_idx in range(seeds_per_sketch):
            run_manager.attempted_count += 1
            if run_manager.is_completed(rec.sample_id, seed_idx):
                run_manager.skipped_resumed_count += 1
                continue

            sample_seed = derive_sample_seed(global_seed, rec.sample_id, seed_idx)
            set_deterministic_mode(sample_seed, device=actual_device)

            try:
                prep_img, prep_tensor, xform = preprocess_sketch(
                    sk_path,
                    resolution=int(prep_cfg.get("resolution", cfg.get("resolution", 512))),
                    line_polarity=prep_cfg.get("line_polarity", "white_on_black"),
                    pad_mode=prep_cfg.get("pad_mode", "letterbox"),
                    binarize_threshold=prep_cfg.get("binarize_threshold"),
                    source_polarity=prep_cfg.get("source_polarity", "auto"),
                )
                prompt, belief_info = _resolve_prompt_and_belief(
                    rec,
                    cfg,
                    sample_seed,
                    seed_idx=seed_idx,
                    seeds_per_sketch=seeds_per_sketch,
                )
                gen_cfg: Dict[str, Any] = cfg
                if isinstance(belief_info, dict) and belief_info.get("sampling_mode") in MIXTURE_MODES:
                    if guidance_cfg.get("regional_binding"):
                        raise ValueError("mixture sampling cannot be combined with regional binding")
                    gen_cfg = dict(cfg)
                    gen_cfg["belief_mixture"] = belief_spec_from_record(
                        belief_info["prompts"],
                        belief_info["scores"],
                        guidance_cfg,
                        sample_seed,
                    )
                if region_rows is not None:
                    row = region_rows.get(rec.sample_id, {})
                    regions = list(row.get("regions") or [])
                    mask_arr = region_masks.get(rec.sample_id)
                    phrases = [str(region["phrase"]) for region in regions]
                    if bool(guidance_cfg.get("regional_shuffle")) and len(phrases) > 1 and mask_arr is not None:
                        mask_arr = mask_arr[roll_assignment(len(phrases))]
                    global_prompt = str(row.get("global_prompt") or prompt)
                    belief_info = dict(belief_info or {})
                    belief_info["regional_concepts"] = [str(region["concept"]) for region in regions]
                    belief_info["regional_probs"] = [float(region["prob"]) for region in regions]
                    belief_info["regional_shuffle"] = bool(guidance_cfg.get("regional_shuffle"))
                    belief_info["regional_deranged"] = bool(guidance_cfg.get("regional_shuffle") and len(phrases) > 1)
                    if phrases and mask_arr is not None and len(phrases) == int(mask_arr.shape[0]):
                        pipe_tok = adapter._ensure_loaded().tokenizer
                        ids, spans, full_prompt = assemble_token_ids(pipe_tok, global_prompt, phrases)
                        assignments = [
                            (span, mask_arr[i])
                            for i, span in enumerate(spans)
                            if span
                        ]
                        prompt = full_prompt
                        if assignments:
                            gen_cfg = dict(cfg)
                            gen_cfg["prompt_input_ids"] = ids
                            gen_cfg["regional_attention"] = {"assignments": assignments}
                    else:
                        prompt = global_prompt
                text_pooled = None
                if conditional_gate_model is not None and conditional_gate_model.use_text and hasattr(adapter, "_ensure_loaded"):
                    pipe_ref = adapter._ensure_loaded()
                    toks = pipe_ref.tokenizer(
                        [prompt],
                        padding="max_length",
                        max_length=pipe_ref.tokenizer.model_max_length,
                        truncation=True,
                        return_tensors="pt",
                    ).to(actual_device)
                    with torch.inference_mode():
                        text_pooled = pipe_ref.text_encoder(toks.input_ids)[1].float()
                norm_ent = float(belief_info.get("normalized_entropy", 0.5)) if isinstance(belief_info, dict) else 0.5
                hook = _build_guidance_hook(
                    cfg,
                    prep_tensor,
                    device=actual_device,
                    dtype=torch_dtype,
                    spatial_gate_model=spatial_gate_model,
                    conditional_gate_model=conditional_gate_model,
                    text_pooled=text_pooled,
                    norm_entropy=norm_ent,
                    sample_seed=sample_seed,
                )
                gen_out = adapter.generate(
                    sketch=prep_img,
                    prompt=prompt,
                    seed=sample_seed,
                    config=gen_cfg,
                    guidance_hook=hook,
                )
                rel_img_path = Path("images") / f"{rec.sample_id}__seed{seed_idx}.png"
                gen_out.image.save(run_dir / rel_img_path)
                run_manager.generated_count += 1
                run_manager.record_sample(
                    {
                        "sample_id": rec.sample_id,
                        "group_id": rec.group_id,
                        "dataset": rec.dataset,
                        "split": rec.split,
                        "seed_idx": seed_idx,
                        "seed": sample_seed,
                        "status": "completed",
                        "sketch_path": str(sk_path),
                        "output_image_path": str(rel_img_path),
                        "prompt_regime": cfg.get("prompt_regime"),
                        "prompt": prompt,
                        "belief_info": belief_info,
                        "transform": xform.__dict__,
                        "generation_metadata": {
                            k: v for k, v in gen_out.metadata.items() if k != "step_logs"
                        },
                        "num_step_logs": len(gen_out.metadata.get("step_logs", [])),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                run_manager.failed_count += 1
                run_manager.record_error(
                    {
                        "sample_id": rec.sample_id,
                        "seed_idx": seed_idx,
                        "seed": sample_seed,
                        "error": str(exc),
                    }
                )
                run_manager.record_sample(
                    {
                        "sample_id": rec.sample_id,
                        "group_id": rec.group_id,
                        "dataset": rec.dataset,
                        "split": rec.split,
                        "seed_idx": seed_idx,
                        "seed": sample_seed,
                        "status": "failed",
                        "error": str(exc),
                    }
                )

    status = "completed" if run_manager.failed_count == 0 else "completed_with_errors"
    meta = run_manager.finalize(
        status=status,
        manifest_hashes=manifest_hashes,
        model_info=model_info,
    )
    if not args.no_compute_log and meta.get("generated_count", 0) > 0:
        hw = meta.get("hardware", {})
        dev_name = hw.get("gpu_name") or ("CPU" if meta.get("gpu_hours", 0.0) == 0.0 else "GPU")
        uses_gpu = meta.get("gpu_hours", 0.0) > 0.0
        append_compute_log(
            log_path=args.compute_log,
            run_id=meta["run_id"],
            start_utc=meta["start_utc"],
            end_utc=meta["end_utc"],
            device_type=dev_name if uses_gpu else "CPU",
            device_count=1 if uses_gpu else 0,
            wall_hours=float(meta["wall_hours"]),
            gpu_hours=float(meta["gpu_hours"]),
            rate_usd_per_gpu_hour=0.59 if uses_gpu else 0.0,
            notes=(
                f"generated={meta['generated_count']}, resumed={meta['skipped_resumed_count']}, "
                f"peak_vram_mb={meta['peak_allocated_vram_mb']}, synthetic={meta['is_synthetic_fixture']}"
            ),
        )
    print(f"Run '{meta['run_id']}' finished with status={status}: generated={meta['generated_count']}, resumed={meta['skipped_resumed_count']}, failed={meta['failed_count']}")
    return 0 if run_manager.failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
