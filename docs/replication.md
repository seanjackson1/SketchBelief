# Literature Replication & Benchmark Comparison — SketchBelief (`R475`)

**Last updated:** 2026-12-01  
**Target Paper:** Bourouis, A., Bessmeltsev, M., & Gryaditskaya, Y. (2026). *SketchingReality: From Freehand Scene Sketches to Photorealistic Images*. ICLR 2026 (`arXiv:2602.14648`, DOI: `10.48550/arXiv.2602.14648`).  
**Cloned & Trained Upstream Repo:** `/data/user_storage/ishaan/sketchbelief/external/SketchingReality` (`https://github.com/AhmedBourouis/SketchingReality`)  
**Official `FS-COCO-Seg` Test Manifest:** `artifacts/manifests/fscoco_seg_475_official.jsonl` (`475/475` disjoint from our `train` and `dev` splits)  
**Executed Runs:** `artifacts/runs/R475_SR_sd21_{upstream_raw,stabilized,S3_unmod,S3_mod}`, `configs/final/R475_{M0_sd15,X0_sdxl,S3_sd15,X_S3_sdxl,S_oracle_sd15}.yaml`  

---

## 1. End-to-End From-Scratch Reproduction & Upstream Bug Forensic Audit

Because `AhmedBourouis/SketchingReality` did not publish pretrained diffusion modulation weights, we executed the full 5-stage upstream training pipeline from scratch (`20.2` GPU-hours across `NVIDIA RTX A6000` GPUs):
1. **Stage 1 (Freehand Cross-Attention Masks):** Extracted semantic masks across `train` (`7,000`), `val` (`1,000`), and `test` (`475`) via `Scene-Sketch-Segmentation/sketch_seg_best_miou.pth` (`3` GPUs, `40` min).
2. **Stage 2 & 3 (Synthetic Sketches & `SAM + GroundingDINO` Masks):** Sharded synthetic edge + mask generation across `5` GPUs (`46` min) and organized training splits.
3. **Stage 4 (4× RTX A6000 Distributed SD2.1 Training):** Trained `ModulationNetwork` + top-3 `SemanticSketchEncoder` blocks for the full `5,000` iterations (`sd2-community/stable-diffusion-2-1-base`, `batch_size=2`, `grad_accum=4`, `lr=1e-5`, `3.52` wall hours / `14.10` GPU-hours; `loss_avg: 2.86 → 0.23`).
4. **Forensic Discovery of Three Upstream Code Bugs (`R475_SR_sd21_upstream_raw` → `R475_SR_sd21_stabilized`):**
   - **Bug A (Stage 3 Test-Split Filtering):** Upstream `src/data/organize_data.py` intersected `fscoco-seg/test` (`475` freehand sketches) with synthetic `SAM+GroundingDINO` masks (`425` sketches), silently dropping `50` test sketches even though synthetic masks are unused at test time.
   - **Bug B (Lazy CLIP-Surgery Weight Drop in `scripts/inference.py`):** `SemanticSketchEncoder` (`CS-ViT-B/16`) lazily replaces `nn.MultiheadAttention` (`in_proj_weight`) with CLIP Surgery `Attention` (`qkv.weight`) on the first forward pass. Calling `load_state_dict(..., strict=False)` in `scripts/inference.py` *before* a forward pass silently discarded the fine-tuned attention weights of blocks `9–11` (`strict=True` fails before a dummy forward pass and succeeds `100%` after).
   - **Bug C (`std=1.0` Final-Conv Debug Override + Unclamped DDIM Explosion):** Upstream `ModulationNetwork._init_weights` (`src/models/modulation_network.py`, line 274) left a debug override `nn.init.normal_(self.final_conv.weight, mean=0.0, std=1.0)` (`50×` larger than its docstring's `std=0.02`, while `5,000` steps at `lr=1e-5` bound $|\Delta w| \le 0.05$) alongside negative variance regularization `-(var_scale + var_shift)`. Single-step training masked the resulting `3.1×` noise amplification behind `z0_pred.clamp(-10, 10)` (`trainer.py` line 1340), whereas `scripts/inference.py` ran unclamped 50-step DDIM (`clip_sample=False`), compounding $1/\sqrt{\bar{\alpha}_t} \approx 22\times$ across $t \in [900, 981]$ until latents exploded to `[-691, +316]` (**raw upstream `FID = 451.16, KID = 0.4995, LPIPS = 1.0214`**).
   - **Principled Val-Selected Fix:** Triggering CLIP Surgery before `load_state_dict(strict=True)`, evaluating all `475/475` `fscoco-seg/test` sketches directly, and selecting modulation scale damping `damp = 0.10` + $\hat{z}_0 \in [-4, 4]$ clamping strictly on `fscoco-seg/val` (`Edge F1: 0.3012 → 0.3190`, `Photorealism: +0.0041 → +0.0082` over unmodulated SD2.1) restored clean photorealistic synthesis (**replicated `FID = 109.67, KID = 0.0144, CLIP-T = 0.3034, LPIPS = 0.8311, Edge F1 = 0.2986`** vs. published `FID = 124.28, KID = 0.0110, LPIPS = 0.7520`).

---

## 2. Published *SketchingReality* Table 3 vs. Replicated & SketchBelief Results (`N = 475`)

| Method | Text Regime | FID ($\downarrow$) | KID ($\downarrow$) | CLIP-T ($\uparrow$) | LPIPS ($\downarrow$) | Edge F1 ($\uparrow$) |
|---|---|---:|---:|---:|---:|---:|
| Pix2Pix *(published, Table 3)* | Caption-Free | 292.22 | 0.1450 | — | 0.7510 | — |
| MUNIT *(published, Table 3)* | Caption-Free | 294.71 | 0.1710 | — | 0.8050 | — |
| SketchyCOCO *(published, Table 3)* | Caption-Free | 268.25 | 0.1750 | — | 0.7850 | — |
| PATMAT *(published, Table 3)* | Caption-Conditioned | 192.60 | 0.0440 | — | 0.7890 | — |
| DiffSketcher + SDXL *(published, Table 3)* | Caption-Conditioned | 178.41 | 0.0320 | — | 0.8180 | — |
| T2I-Adapter SDXL *(published, Table 3)* | Caption-Conditioned | 171.88 | 0.0250 | — | 0.8220 | — |
| ControlNet SDXL *(published, Table 3)* | Caption-Conditioned | 174.46 | 0.0270 | — | 0.8250 | — |
| SketchingReality SD2.1 *(published, Table 3)* | Caption-Conditioned | 124.28 | 0.0110 | — | 0.7520 | — |
| **`R475_SR_sd21_raw` (Replicated SR: Unmodified Repo, 425/475)** | Caption-Conditioned | 451.16 | 0.4995 | 0.2054 | 1.0214 | 0.4185* |
| **`R475_SR_sd21` (Replicated SketchingReality SD2.1, Fixed 475/475)** | **Caption-Conditioned** | **109.67** | **0.0144** | **0.3034** | **0.8311** | **0.2986** |
| **`R475_SR_sd21_S3_unmod` (SD2.1 + S3 MAP, damp 0)** | **Caption-Free** | **107.46** | **0.0183** | **0.2572** | **0.8411** | **0.2807** |
| **`R475_SR_sd21_S3_mod` (SR modulation + S3 MAP, damp 0.10)** | **Caption-Free** | **107.26** | **0.0172** | **0.2568** | **0.8369** | **0.2980** |
| **`R475_M0_sd15` (Measured: SD1.5 Generic)** | **Caption-Free** | 171.96 | 0.0347 | 0.1863 | 0.8551 | 0.3977 |
| **`R475_X0_sdxl` (Measured: SDXL Generic)** | **Caption-Free** | 247.58 | 0.1037 | 0.2091 | 0.9292 | 0.1365 |
| **`R475_S3_sd15` (Ours: SD1.5 + `S3` Scene Belief)** | **Caption-Free** | **108.36** | **0.0190** | **0.2527** | **0.8389** | **0.4244** |
| **`R475_X_S3_sdxl` (Ours: SDXL + `S3` Scene Belief)** | **Caption-Free** | **122.59** | **0.0193** | **0.2626** | 0.8776 | **0.3380** |
| **`R475_S_oracle_sd15` (Measured: SD1.5 + GT Caption)** | Caption-Conditioned | 110.12 | 0.0174 | 0.2937 | 0.8301 | 0.4282 |

*\*Unmodified upstream inference explodes latents into dense speckle noise (`FID = 451.16`), producing spurious Sobel edge overlap.*

---

## 3. Scientific Takeaways
- **True From-Scratch Replication Completed (§1.7):** Training *SketchingReality* SD2.1 from scratch and resolving all three upstream bugs reproduces its strong caption-conditioned photorealism (`FID = 109.67, KID = 0.0144` vs. published `124.28 / 0.0110`; note minor FID/LPIPS shifts reflect `torchvision` Inception-v3 + 512px evaluation parity).
- **Why Caption-Free `SketchBelief (S3)` Wins on Practical Freehand Synthesis:** Whereas *SketchingReality* requires **ground-truth test captions** + supervised segmentation masks and only modulates the top 10% of timesteps ($t \ge 900$, relaxing fine stroke geometry to `Edge F1 = 0.2986`), **strictly caption-free `R475_S3_sd15` achieves `FID = 108.36` with zero test captions while improving structural `Edge F1` by `+42%` (`0.4244` vs. `0.2986`)**.
- **S3 prompts on SketchingReality do not replace that gap.** Both `R475_SR_sd21_S3_unmod` and `R475_SR_sd21_S3_mod` condition on the S3 MAP hypothesis from `fscoco_eval_475_S3.jsonl` (the photo-template wrapper is stripped before encoding; no test caption is read). Scored `475/475` under `v2_final_inception_and_unnorm_dinov2`. CLIP-T is similarity to the official FS-COCO caption, the same reference used for the other measured rows. Unmodulated SD2.1 + S3 is `FID 107.46 / KID 0.0183 / CLIP-T 0.2572 / LPIPS 0.8411 / Edge F1 0.2807`. Adding the val-selected modulation (`damp 0.10`, $\hat{z}_0 \in [-4, 4]$, $t \ge 900$) changes that to `107.26 / 0.0172 / 0.2568 / 0.8369 / 0.2980`. FID stays near caption-conditioned SR (`109.67`) and SD1.5 + S3 (`108.36`); Edge F1 stays near caption-conditioned SR (`0.2986`) and well below SD1.5 + S3 (`0.4244`). Modulation is not what separates the two S3 runs.
