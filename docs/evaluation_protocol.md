# Evaluation Protocol — SketchBelief (`v2_final` Suite & Blinded 2AFC Protocol)

**Last updated:** 2026-11-30  
**Registry & Implementations:** `src/sketchbelief/evaluation/{registry,metrics,aggregation,human_eval}.py`, `scripts/{evaluate,compare_runs,analyze_human_eval_2afc}.py`

---

## 1. Automated Metric Suite (`v2_final_inception_and_unnorm_dinov2`)

Post-midpoint audit resolved three metric artifacts in the midpoint evaluator: (i) midpoint `fid`/`kid` had been computed on L2-normalized DINOv2 vectors (`~1.28`), which was not comparable to standard literature Inception-v3 FID (`~110–290`); (ii) `sketch_image_retrieval_similarity` had fed white-on-black inverted ControlNet tensors into DINOv2; and (iii) `SDXL` (`1024×1024`) vs. `SD1.5` (`512×512`) required unified resolution parity (`--eval-resolution 512`) for LPIPS and Sobel Edge F1.

| Metric | Dimension | Direction | Implementation & Fairness Guard |
|---|---|---|---|
| `fid` | Image realism | Lower ($\downarrow$) | Standard **Inception-v3** (`IMAGENET1K_V1` unnormalized `2048`-d `pool3` features); strict guard `N >= 50` |
| `kid` | Image realism | Lower ($\downarrow$) | Unbiased degree-3 polynomial MMD$^2$ on unnormalized `2048`-d **Inception-v3** features; guard `N >= 20` |
| `fd_dinov2` / `kd_dinov2` | Perceptual distribution | Lower ($\downarrow$) | Properly named **unnormalized `facebook/dinov2-large`** (`1024`-d) Fréchet / Kernel distance (Stein et al., NeurIPS 2023) |
| `structural_edge_f1` | Sketch geometry | Higher ($\uparrow$) | `512×512` Sobel gradient edge F1 with `r = 2` px dilation tolerance (`--eval-resolution 512` parity across SD1.5 & SDXL) |
| `structural_edge_recall_tol` | Sketch stroke recall | Higher ($\uparrow$) | Tolerance-aware foreground sketch-stroke edge recall (`r = 2` px) |
| `structural_chamfer_l1` | Sketch geometry | Lower ($\downarrow$) | Symmetric 2D exact Euclidean distance transform (px @ `512×512`) |
| `sketch_image_retrieval_similarity` | Cross-modal structure | Higher ($\uparrow$) | Black-on-white letterboxed sketch vs. generated image cosine similarity (`sketch_retrieval_polarity="black_on_white"`) |
| `clip_similarity` (`CLIP-T`) | Semantic alignment | Higher ($\uparrow$) | Held-out `openai/clip-vit-base-patch32` image–caption cosine similarity against reference GT caption |
| `clip_photorealism` | Photographic margin | Higher ($\uparrow$) | CLIP margin $\cos(I, \text{"a real photograph"}) - \cos(I, \text{"a sketch or drawing"})$ |
| `lpips_distance` | Perceptual distance | Lower ($\downarrow$) | AlexNet `lpips` at unified `512×512` resolution |
| `categorical_nll` / `brier_score` / `ece` | Level-2 calibration | Lower ($\downarrow$) | Proper categorical NLL, multi-class Brier score, and 10-bin ECE on mutually exclusive hypothesis sets |
| `multilabel_brier` | Level-1 calibration | Lower ($\downarrow$) | Mean binary Brier score across multi-label presence predictions |
| `jensen_shannon_divergence` | Human ambiguity coverage | Lower ($\downarrow$) | Base-2 normalized $\text{JSD}(\hat{p}_{\text{gen}} \parallel p_{\text{human}}) \in [0, 1]$ over 128 THINGS concepts using held-out `CLIP-B/32` |
| `within_sketch_diversity` | Multi-seed diversity | Higher ($\uparrow$) | Mean pairwise cosine distance across $M$ seeds per sketch (`M = 12` on SEVA) |

---

## 2. Paired Automated & Double-Blind 2AFC Statistical Testing

1. **Automated Paired Comparisons (`scripts/compare_runs.py`):**
   - Aligns `(sample_id, seed_idx)` pairs across runs and computes paired differences $\Delta_i$, 1,000–10,000 sketch-clustered bootstrap **95% CIs**, paired $t$-tests, and two-sided Wilcoxon signed-rank tests.
2. **Double-Blind 2AFC Human Preference Study (`src/sketchbelief/evaluation/human_eval.py`):**
   - **Design:** Author-stratified `N = 50` FS-COCO `eval_cohort` sketches evaluated by `R = 3` independent raters (`ishaan`, `michael`, `sean`) across 3 prespecified contrasts (`S3` vs. `M0`, `G4_full` vs. `G0_match`, `X_S3` SDXL vs. `S3` SD1.5) + `6` mirrored Left/Right repeat checks = `156` blinded trials/rater (`936` total judgments across Photorealism and Sketch Faithfulness).
   - **Blinding Integrity:** Uniform `512×512` LANCZOS JPEG stimuli, opaque SHA-256 filenames, exact `25/25` Left/Right counterbalancing per contrast, independent per-rater trial-order permutations, and `answer_key_SECRET.json` isolated outside the rater packet.
   - **Estimand & Inference:** Aggregates rater votes within each sketch (`+1` target, `0` tie, `-1` baseline) to avoid rater pseudoreplication; reports sketch-clustered 10,000-resample bootstrap 95% CIs on win scores $\in [0, 1]$, symmetric paired Wilcoxon signed-rank tests ($r_{\mathrm{rb}}$), exact sign/Wilson tests, **Holm–Bonferroni** step-down adjustment across all 6 primary tests, **Gwet's $AC_1$** + **Fleiss' $\kappa$** inter-rater agreement, intra-rater repeat consistency, and exact binomial MDE sensitivity analysis ($\pi_{\text{MDE}} = 0.704$ at 80% power, $\alpha=.05$).
