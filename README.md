# SketchBelief: Uncertainty-Aware Guidance for Sketch-Conditioned Diffusion Models

**Course:** CMU 10-423 / 10-623 / 10-723 Generative AI (Fall 2026)  
**Authors:** Ishaan Masilamony, Michael Liu, Sean Jackson  
**Branch:** `main`  
**Status:** The experiments, replications, and human evaluation described below are complete.

---

SketchBelief asks whether a diffusion model can turn a rough scene sketch into a realistic image without being given the ground-truth caption. The system predicts a calibrated set of possible scene descriptions from the sketch, then uses those beliefs to guide a frozen ControlNet pipeline. We tested the approach on FS-COCO, compared its uncertainty with human responses from SEVA, and ran a double-blind preference study.

## What we found

1. **Scene hypotheses account for most of the improvement.** Our main `S3` model separates multi-label concept detection from the choice among full-scene hypotheses, with its categorical temperature fit only on the development split ($T_{\text{cat}}=0.0313$). On the 200-sketch FS-COCO evaluation cohort, it lowers caption-free Inception-v3 FID from `209.44` (`M0`) to `144.72`, close to the ground-truth-caption oracle at `143.01`. CLIP-T rises from `0.1845` to `0.2587`, and Structural Edge F1 rises from `0.3905` to `0.4274`.

2. **The result holds on the separate 475-sketch benchmark.** We reproduced *SketchingReality* SD2.1 from scratch, including its 5,000-step training run on four RTX A6000 GPUs, and fixed three upstream bugs. The repaired caption-conditioned model reaches FID `109.67`, KID `0.0144`, and Edge F1 `0.2986`, compared with the published FID of `124.28`. Without test captions, `R475_S3_sd15` reaches FID `108.36` and Edge F1 `0.4244`; the SDXL version lowers its zero-shot FID from `247.58` to `122.59` with CLIP-T `0.2626`.

3. **The model's uncertainty tracks human ambiguity.** On 6,144 held-out SEVA sketches drawn under 4-, 8-, 16-, and 32-second limits, temperature calibration lowers 10-bin ECE from `0.1880` to `0.0314`. Model entropy correlates with human recognition entropy at Spearman $\rho=0.387$–$0.398$ ($p<10^{-230}$). With 12 samples per sketch, stratified belief sampling lowers Jensen–Shannon divergence from `0.8618` for the generic baseline and `0.6925` for shuffled beliefs to `0.3840`, while Top-3 Human Recall rises from `0.183` to `0.411`.

4. **The spatial gate was not the main source of the gains.** We found that our earlier gated runs had a higher effective ControlNet scale (`0.64`–`0.70`) than the `0.60` baseline. After matching the mean scale at `0.65`, the full `G4_full` gate beats the simpler `G1_time` and `G2_static` gates on Edge F1 (`0.4031` vs. `0.3700` and `0.3935`) and slightly improves `clip_photorealism` (`+0.0046`). It does not beat the constant `G0_match` control (FID `144.72`, Edge F1 `0.4274`) or the inverted and shuffled controls, which points to the semantic scene belief as the main driver.

5. **Human raters preferred the scene-belief model.** Three raters completed a double-blind 2AFC study covering 50 sketches and 936 judgments. For `S3` versus `M0`, the sketch-faithfulness result was `79.3%` win, `18.0%` tie, and `2.7%` loss (win score `0.883`, Wilcoxon $W=0.0$, $p_{\text{Holm}}<.001$, Gwet's $AC_1=0.63$). The photorealism win score was `0.640` (`42.0%` win, `44.0%` tie, `14.0%` loss; $p_{\text{Holm}}=.002$). The study also confirmed the faithfulness drop from `G0_match` to `G4_full` and the photorealism advantage of SD1.5 over SDXL on these freehand sketches.

---

## Repository structure

```text
configs/
  final/                 # All final-phase YAML configs (scale frontier, S1-S4, SDXL, G0-G5/controls, Prefix, R475)
  experiments/           # Midpoint controlled comparison configs (A-E, R)
src/sketchbelief/
  data/                  # Manifest schema, Union-Find author/group split isolation, stroke-prefix slicing, FS-COCO/SEVA
  beliefs/               # CategoricalBelief (MAP, i.i.d., stratified, shuffle_weights, temperature), 2D EDT spatial maps
  models/                # SD1.5 & SDXL ControlNet adapters, GuidanceSchedule, SpatialGateNet, ConditionalMultiScaleGate
  evaluation/            # Inception-v3 FID/KID, unnorm FD_DINOv2, CLIP, LPIPS, Edge F1/Recall/Chamfer, Brier/NLL/ECE,
                         # paired bootstrap CIs, and double-blind 2AFC human study builder + statistical analyzer
  utils/                 # Deterministic hash seeds, resumable RunManager, compute CSV tracker
scripts/                 # CLI entrypoints for data, belief/VLM/gate training, generation, evaluation, and 2AFC
tests/                   # Unit & integration test suite
docs/                    # Dataset and evaluation protocols, replication audit, and compute log
```

---

## Running the project

### 1. Set up the environment and run the tests
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
echo "$(pwd)/src" > .venv/lib/python3.12/site-packages/sketchbelief.pth
.venv/bin/pytest -v
```

### 2. Train and run the scene-belief model
```bash
# Train the two-level CLIP-L/14@336 model and export the S2, S3, and prefix manifests
.venv/bin/python scripts/train_scene_belief_v2.py --device cuda:0

# Predict calibrated S3 hypotheses from sketches alone
.venv/bin/python scripts/predict_scene_belief.py \
  --manifest /data/user_storage/ishaan/sketchbelief/manifests_final/fscoco_eval_475.jsonl \
  --out-manifest /data/user_storage/ishaan/sketchbelief/manifests_final/fscoco_eval_475_S3.jsonl \
  --device cuda:0

# Generate the open-vocabulary S4 candidates with Qwen2.5-VL and score them with CLIP
.venv/bin/python scripts/generate_vlm_hypotheses.py --device cuda:0

# Calibrate and evaluate uncertainty against the SEVA human responses
.venv/bin/python scripts/eval_seva_belief.py --device cuda:0
```

### 3. Train and evaluate the conditional gate
```bash
# Train one of the conditional multi-scale gate variants
.venv/bin/python scripts/train_conditional_gate.py --mode hyp_time_spatial --batch-size 4 --device cuda:0

# Generate images and evaluate a run
.venv/bin/python scripts/generate.py --config configs/final/G0_match_sd15_s3.yaml --device cuda:0
.venv/bin/python scripts/evaluate.py --run-dir /data/user_storage/ishaan/sketchbelief/runs_final/G0_match_sd15_s3 --device cuda:0 --eval-resolution 512

# Compare two runs with paired bootstrap intervals and a Wilcoxon test
.venv/bin/python scripts/compare_runs.py \
  --run-a artifacts/runs/baseline_target_attempt \
  --run-b /data/user_storage/ishaan/sketchbelief/runs_final/G0_match_sd15_s3

# Run the 12-sample SEVA coverage benchmark
.venv/bin/python scripts/eval_seva_coverage.py --device cuda:0
```

### 4. Run the double-blind 2AFC study
```bash
# Build the 156-trial blinded rater packet, serve it locally, and analyze rater JSONs
.venv/bin/python scripts/build_human_eval_2afc.py
.venv/bin/python scripts/serve_human_eval.py --port 8765
.venv/bin/python scripts/analyze_human_eval_2afc.py
```
