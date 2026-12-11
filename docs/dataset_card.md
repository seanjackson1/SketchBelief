# Dataset Card & Data Contract — SketchBelief

**Last updated:** 2026-11-30 (All FS-COCO & SEVA final evaluation, prefix, and 2AFC cohorts validated)  
**Owner (per Proposal §6):** Michael Liu (FS-COCO & SEVA data prep, annotation quality)

---

## 1. Primary Target Datasets

### 1.1 FS-COCO (Freehand Sketches of Common Objects in Context)
- **Origin & Citation:** Chowdhury et al. (ECCV 2022, `arXiv:2203.02113`, DOI: `10.1007/978-3-031-20074-8_15`).
- **License / Rights:** Creative Commons Attribution-NonCommercial 4.0 International (**CC BY-NC 4.0**).
- **Scale & Modalities:** `10,000` freehand scene sketches from `100` participants with sequential stroke coordinates, timing, paired MS-COCO images, and natural language captions.
- **Partial-Sketch Construction (Proposal §2):** We retain the first **$25\%$, $50\%$, $75\%$, or $100\%$** of sequential strokes ($S_k$) via `extract_stroke_prefix` (`src/sketchbelief/data/preprocessing.py`), using verified `256x256` stroke canvas coordinates matching `raster_sketches`, and strictly refusing to infer stroke order from raster images.
- **Leakage Guards (Proposal §2):** Union-Find connected-component splits in `create_grouped_splits` (`src/sketchbelief/data/splits.py`) ensure disjoint `train` (`7,000`), `dev` (`1,000`), and `eval` (`2,000`) splits with **zero overlap on both `author_id` (`100` users) and `group_id` (`10,000` MS-COCO images)**, verified by `validate_manifest`.
- **Local Status:** **Staged & Validated (`data/fs_coco/`)** — `10,000/10,000` sketches (`256x256` -> `512x512` `white_on_black`), `10,000/10,000` paired MS-COCO reference photos, `10,000/10,000` stroke JSONs (`strokes/*.json`), `100%` caption coverage, `0` missing/corrupt/leakage errors.

### 1.2 SEVA (Sketch Evaluation of Visual Abstraction)
- **Origin & Citation:** Mukherjee et al. (NeurIPS 2023 / `arXiv:2312.03035`, `cogtoolslab/visual_abstractions_benchmarking_public2023`).
- **Scale & Modalities:** **`89,797`** sparse human object sketches (`300x300` PNGs across `128` THINGS concepts and `{4000, 8000, 16000, 32000}` ms time budgets in `neurips_DB_human_clean.csv`) alongside `things128_images` and the official Dropbox recognition experiment archive containing **`99,715`** trial-level human free-text recognition responses (`human_recog_df.csv`, columns `subjectID`, `response`, `filename_recog`, `_id`, `concept`, `abstraction`) and **`147,456`** sketch recognition summaries (`human_sketches_R_df.csv` with empirical `entropy` and `mean_top1_accuracy`).
- **Proposal Limitation & Separation Rule:** With `human_recog_df.csv` staged locally, repeated item-level human recognition responses are directly available to construct empirical interpretation distributions per sketch ID for post-midpoint $b_\phi$ calibration (`Brier`, `ECE`, `JSD`). SEVA remains strictly separated from FS-COCO scene generation.
- **Local Status:** **Staged & Validated (`data/seva/`)** — `seva_all.jsonl` indexes **`89,797`** clean PNG sketches (`0` missing files, `100%` existence verified + `2,000` sampled PIL decodes verified).

---

## 2. Canonical Manifest Schema & Preprocessing

Each record in `artifacts/manifests/*.jsonl` includes:
`sample_id`, `dataset`, `split`, `sketch_path`, `image_path`, `captions`, `stroke_path`, `group_id` (MS-COCO `image_id`), `author_id` (sketch drawer ID), and `metadata`.

- **Preprocessing:** `512 x 512` `letterbox` padding with `BICUBIC` resampling, explicit `CoordinateTransform` metadata, and automatic polarity normalization to `white_on_black` 3-channel RGB `[0, 1]` for ControlNet Scribble.
- **Prompt Isolation (Proposal §2):** Sketch-only generation is evaluated first (`prompt_regime: generic_template` or `predicted_belief`); descriptive target captions are strictly excluded from inference unless `prompt_regime == "oracle_caption"`.
- **Immutable Cohorts (`seed=42`):**
  - `artifacts/manifests/`: `smoke` (`N=8`), `pilot` (`N=24`), `eval_cohort` (`N=200`), `fscoco_{train,dev,eval}.jsonl` (`7,000 / 1,000 / 2,000`).
  - `/data/user_storage/ishaan/sketchbelief/manifests_final/`:
    - `fscoco_eval_S2_clip_l14_44noun.jsonl` & `fscoco_eval_S3_clip_l14_scene_hyps.jsonl` (`N=200`, strictly sketch-inferred beliefs).
    - `fscoco_eval_S4_qwen25vl_calibrated.jsonl` (`N=200`, `Qwen2.5-VL-7B` + calibrated `CLIP-L/14@336` beliefs).
    - `fscoco_eval_S3_prefix_{25,50,75}pct_ready.jsonl` (`N=200` each, rendered sequential stroke prefixes).
    - `fscoco_eval_475.jsonl` & `fscoco_eval_475_S3.jsonl` (`N=475` stratified *SketchingReality* benchmark draw from untouched `eval`).
    - `seva_eval/seva_test_cohort_200.jsonl` (`N=200` stratified across `4s/8s/16s/32s` & human entropy tertiles from `6,144` untouched SEVA test sketches; calibrated on disjoint `2,048` `seva_dev` sketches across `99,715` human trials).
    - `human_eval_2afc/`: Author-stratified `N=50` FS-COCO `eval_cohort` sketches (`156` blinded trials × `3` raters = `468` trials / `936` perceptual judgments).
- **Synthetic Test Fixtures:** `artifacts/synthetic_fixtures/` (`16` samples with disjoint synthetic `author_id`s, `group_id`s, and vector strokes) strictly for offline tests and CUDA diagnostics—never reported as target-task results.
