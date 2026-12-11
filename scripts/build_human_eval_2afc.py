#!/usr/bin/env python3
"""Build a self-contained, double-blind 2AFC human evaluation packet (HTML + stimuli + secret key).

Design guarantees:
  - Author-stratified N=50 sketches from FS-COCO `eval_cohort` across 3 prespecified contrasts
    (150 primary trials) + 6 mirrored intra-rater consistency checks = 156 blinded trials.
  - Exact 50/50 Left (Option A) vs Right (Option B) counterbalancing within each contrast.
  - Resolution & format parity: all generated images are resampled with LANCZOS to 512x512 RGB JPEG
    (quality=92) under opaque SHA-256 tokens so SD1.5 (512px) vs SDXL (1024px) cannot be unblinded.
  - Zero method names, run IDs, or captions appear anywhere inside `rater_packet/` or the `.zip`.
  - Works 100% offline from `file://` (via `trials_blinded.js`, avoiding browser CORS blocks on local JSON)
    AND supports live server auto-save when hosted via `scripts/serve_human_eval.py`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sketchbelief.data import preprocess_sketch, read_manifest
from sketchbelief.evaluation.human_eval import (
    PRESPECIFIED_CONTRASTS,
    make_opaque_token,
    select_stratified_sketch_cohort,
)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SketchBelief — Blinded 2AFC Human Evaluation</title>
<style>
  :root {
    --bg: #0f172a;
    --card: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #e76f51;
    --accent2: #2a9d8f;
    --selected: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 16px 24px 40px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text);
  }
  header {
    max-width: 1360px; margin: 0 auto 14px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    background: var(--card); padding: 12px 18px; border-radius: 10px; border: 1px solid var(--border);
  }
  .title-block h1 { margin: 0; font-size: 1.15rem; letter-spacing: 0.2px; }
  .title-block p { margin: 3px 0 0; font-size: 0.82rem; color: var(--muted); }
  .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  select, input[type="text"], button {
    background: #0b1220; color: var(--text); border: 1px solid var(--border);
    padding: 7px 11px; border-radius: 6px; font-size: 0.86rem; cursor: pointer;
  }
  button:hover { border-color: var(--selected); }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  button.success { background: var(--accent2); border-color: var(--accent2); color: #fff; font-weight: 600; }
  .progress-wrap { max-width: 1360px; margin: 0 auto 14px; }
  .progress-bar-bg { width: 100%; height: 8px; background: var(--card); border-radius: 99px; overflow: hidden; }
  .progress-bar-fg { height: 100%; background: linear-gradient(90deg, var(--accent2), var(--selected)); width: 0%; transition: width 0.18s ease; }
  .progress-meta { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--muted); margin-top: 5px; }
  .arena {
    max-width: 1360px; margin: 0 auto;
    display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px;
  }
  .img-card {
    background: var(--card); border: 2px solid var(--border); border-radius: 10px;
    padding: 10px; text-align: center; transition: border-color 0.15s;
  }
  .img-card h3 { margin: 2px 0 8px; font-size: 0.95rem; color: #e2e8f0; }
  .img-card img {
    width: 100%; max-width: 410px; aspect-ratio: 1 / 1; object-fit: contain;
    border-radius: 6px; background: #fff; cursor: zoom-in;
  }
  .questions {
    max-width: 1360px; margin: 16px auto 0;
    display: grid; grid-template-columns: 1fr 1fr; gap: 16px;
  }
  .q-box {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }
  .q-box.active-q { border-color: var(--selected); box-shadow: 0 0 0 1px rgba(56,189,248,0.25); }
  .q-title { font-weight: 600; font-size: 0.95rem; margin-bottom: 4px; }
  .q-sub { font-size: 0.81rem; color: var(--muted); margin-bottom: 12px; }
  .choice-row { display: grid; grid-template-columns: 1fr 0.7fr 1fr; gap: 10px; }
  .choice-btn {
    padding: 11px 8px; border-radius: 8px; font-weight: 600; font-size: 0.9rem;
    background: #0b1220; border: 2px solid var(--border); color: var(--text);
  }
  .choice-btn.picked {
    background: rgba(56, 189, 248, 0.18); border-color: var(--selected); color: #fff;
  }
  .kbd {
    display: inline-block; padding: 1px 5px; font-size: 0.73rem; border-radius: 4px;
    background: #1e293b; border: 1px solid #475569; color: #cbd5e1; margin-left: 5px;
  }
  .nav-bar {
    max-width: 1360px; margin: 14px auto 0;
    display: flex; justify-content: space-between; align-items: center; color: var(--muted); font-size: 0.82rem;
  }
  #statusBanner {
    max-width: 1360px; margin: 12px auto 0; padding: 10px 14px; border-radius: 8px;
    display: none; font-size: 0.88rem; font-weight: 500;
  }
  #zoomModal {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.86);
    z-index: 999; align-items: center; justify-content: center; cursor: zoom-out;
  }
  #zoomModal img { max-width: 90vw; max-height: 90vh; border-radius: 8px; background: #fff; }
  @media (max-width: 960px) {
    .arena { grid-template-columns: 1fr; }
    .questions { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>

<header>
  <div class="title-block">
    <h1>SketchBelief — Double-Blind 2AFC Perceptual Study</h1>
    <p>Judge purely from the input sketch &amp; the two anonymous images (512&times;512). Progress auto-saves after every click.</p>
  </div>
  <div class="controls">
    <label for="raterSelect" style="font-size:0.84rem;color:var(--muted);">Rater ID:</label>
    <select id="raterSelect">
      <option value="ishaan">ishaan</option>
      <option value="michael">michael</option>
      <option value="sean">sean</option>
      <option value="custom">other...</option>
    </select>
    <input type="text" id="customRater" placeholder="enter rater id" style="display:none;width:120px;" />
    <button onclick="jumpUnanswered()">Next Unanswered</button>
    <button class="success" onclick="exportOrSubmit()">Save / Export JSON</button>
  </div>
</header>

<div class="progress-wrap">
  <div class="progress-bar-bg"><div class="progress-bar-fg" id="progFg"></div></div>
  <div class="progress-meta">
    <span id="trialCounter">Trial 1 / 156</span>
    <span id="completionStats">0 / 156 completed (0%)</span>
  </div>
</div>

<div class="arena">
  <div class="img-card">
    <h3>Input Freehand Sketch</h3>
    <img id="imgSketch" src="" alt="Input Sketch" onclick="openZoom(this.src)" />
  </div>
  <div class="img-card" id="cardA">
    <h3>Candidate A (Left)</h3>
    <img id="imgA" src="" alt="Option A" onclick="openZoom(this.src)" />
  </div>
  <div class="img-card" id="cardB">
    <h3>Candidate B (Right)</h3>
    <img id="imgB" src="" alt="Option B" onclick="openZoom(this.src)" />
  </div>
</div>

<div class="questions">
  <div class="q-box active-q" id="qboxPhoto">
    <div class="q-title">1. Visual Photorealism &amp; Naturalness</div>
    <div class="q-sub">Which image looks more like a real, natural photograph (free of sketch/cartoon artifacts)?</div>
    <div class="choice-row">
      <button class="choice-btn" id="btnPhotoA" onclick="pick('photorealism','A')">Candidate A <span class="kbd">Q</span></button>
      <button class="choice-btn" id="btnPhotoTie" onclick="pick('photorealism','TIE')">Tie <span class="kbd">W</span></button>
      <button class="choice-btn" id="btnPhotoB" onclick="pick('photorealism','B')">Candidate B <span class="kbd">E</span></button>
    </div>
  </div>

  <div class="q-box" id="qboxFaith">
    <div class="q-title">2. Sketch Faithfulness &amp; Scene Alignment</div>
    <div class="q-sub">Which image more faithfully depicts the plausible objects, count, and spatial layout drawn in the sketch?</div>
    <div class="choice-row">
      <button class="choice-btn" id="btnFaithA" onclick="pick('faithfulness','A')">Candidate A <span class="kbd">A</span></button>
      <button class="choice-btn" id="btnFaithTie" onclick="pick('faithfulness','TIE')">Tie <span class="kbd">S</span></button>
      <button class="choice-btn" id="btnFaithB" onclick="pick('faithfulness','B')">Candidate B <span class="kbd">D</span></button>
    </div>
  </div>
</div>

<div class="nav-bar">
  <div>
    <button onclick="step(-1)">&larr; Prev <span class="kbd">&larr;</span></button>
    <button onclick="step(1)">Next &rarr; <span class="kbd">&rarr;</span></button>
  </div>
  <div>Shortcuts: <b>Q / W / E</b> = Photorealism (A / Tie / B) &nbsp;|&nbsp; <b>A / S / D</b> = Faithfulness (A / Tie / B, auto-advances!) &nbsp;|&nbsp; Click any image to zoom</div>
</div>

<div id="statusBanner"></div>
<div id="zoomModal" onclick="this.style.display='none'"><img id="zoomImg" src="" alt="Zoomed" /></div>

<script src="trials_blinded.js"></script>
<script>
(function() {
  const DATA = window.BLINDED_PACKET;
  let raterId = localStorage.getItem("sb_2afc_active_rater") || "ishaan";
  const raterSel = document.getElementById("raterSelect");
  const customInp = document.getElementById("customRater");
  if (["ishaan", "michael", "sean"].includes(raterId)) {
    raterSel.value = raterId;
  } else {
    raterSel.value = "custom";
    customInp.style.display = "inline-block";
    customInp.value = raterId;
  }

  function hashStr(s) {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  // Deterministic per-rater trial order permutation so raters don't share identical fatigue/order effects
  function getOrderedTrials(rid) {
    const arr = DATA.trials.slice();
    let state = hashStr(DATA.study_id + "::" + rid) || 1;
    function nextRand() {
      state ^= state << 13; state >>>= 0;
      state ^= state >>> 17; state >>>= 0;
      state ^= state << 5;  state >>>= 0;
      return (state >>> 0) / 4294967296;
    }
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(nextRand() * (i + 1));
      const tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
    }
    return arr;
  }

  let orderedTrials = getOrderedTrials(raterId);
  let idx = 0;

  function storageKey(rid) { return "sb_2afc_resp_" + DATA.study_id + "_" + rid; }
  function loadResponses() {
    try { return JSON.parse(localStorage.getItem(storageKey(raterId)) || "{}"); }
    catch (e) { return {}; }
  }
  function saveResponses(obj) {
    localStorage.setItem(storageKey(raterId), JSON.stringify(obj));
  }

  let responses = loadResponses();

  function switchRater(newId) {
    raterId = (newId || "ishaan").trim().toLowerCase();
    localStorage.setItem("sb_2afc_active_rater", raterId);
    orderedTrials = getOrderedTrials(raterId);
    responses = loadResponses();
    idx = 0;
    jumpUnanswered(true);
    render();
  }

  raterSel.addEventListener("change", function() {
    if (this.value === "custom") {
      customInp.style.display = "inline-block";
      customInp.focus();
    } else {
      customInp.style.display = "none";
      switchRater(this.value);
    }
  });
  customInp.addEventListener("change", function() {
    if (this.value.trim()) switchRater(this.value.trim());
  });

  function isComplete(tid) {
    const r = responses[tid];
    return r && r.photorealism && r.faithfulness;
  }

  function render() {
    const t = orderedTrials[idx];
    document.getElementById("imgSketch").src = t.sketch;
    document.getElementById("imgA").src = t.option_a;
    document.getElementById("imgB").src = t.option_b;
    const r = responses[t.trial_id] || {};

    [["btnPhotoA", "photorealism", "A"], ["btnPhotoTie", "photorealism", "TIE"], ["btnPhotoB", "photorealism", "B"],
     ["btnFaithA", "faithfulness", "A"], ["btnFaithTie", "faithfulness", "TIE"], ["btnFaithB", "faithfulness", "B"]
    ].forEach(([bid, dim, val]) => {
      document.getElementById(bid).classList.toggle("picked", r[dim] === val);
    });

    document.getElementById("qboxPhoto").classList.toggle("active-q", !r.photorealism);
    document.getElementById("qboxFaith").classList.toggle("active-q", !!r.photorealism && !r.faithfulness);

    const doneCount = orderedTrials.filter(x => isComplete(x.trial_id)).length;
    const pct = Math.round((100 * doneCount) / orderedTrials.length);
    document.getElementById("progFg").style.width = pct + "%";
    document.getElementById("trialCounter").textContent = "Trial " + (idx + 1) + " / " + orderedTrials.length + "  (ID: " + t.trial_id + ")";
    document.getElementById("completionStats").textContent = doneCount + " / " + orderedTrials.length + " completed (" + pct + "%)";
  }

  window.pick = function(dim, val) {
    const t = orderedTrials[idx];
    if (!responses[t.trial_id]) responses[t.trial_id] = {};
    responses[t.trial_id][dim] = val;
    responses[t.trial_id].updated_utc = new Date().toISOString();
    saveResponses(responses);
    render();
    if (dim === "faithfulness" && responses[t.trial_id].photorealism && idx < orderedTrials.length - 1) {
      setTimeout(() => { idx++; render(); }, 110);
    }
  };

  window.step = function(delta) {
    idx = Math.max(0, Math.min(orderedTrials.length - 1, idx + delta));
    render();
  };

  window.jumpUnanswered = function(silent) {
    const nextIdx = orderedTrials.findIndex(x => !isComplete(x.trial_id));
    if (nextIdx >= 0) {
      idx = nextIdx;
      render();
    } else if (!silent) {
      showBanner("All " + orderedTrials.length + " trials are complete! Click 'Save / Export JSON' to submit.", "#065f46");
    }
  };

  window.openZoom = function(src) {
    document.getElementById("zoomImg").src = src;
    document.getElementById("zoomModal").style.display = "flex";
  };

  function showBanner(msg, bg) {
    const el = document.getElementById("statusBanner");
    el.textContent = msg;
    el.style.background = bg || "#1e3a8a";
    el.style.display = "block";
  }

  window.exportOrSubmit = async function() {
    const doneCount = orderedTrials.filter(x => isComplete(x.trial_id)).length;
    const payload = {
      study_id: DATA.study_id,
      rater_id: raterId,
      exported_utc: new Date().toISOString(),
      completed_trials: doneCount,
      total_trials: orderedTrials.length,
      responses: responses
    };
    let savedServer = false;
    if (window.location.protocol.startsWith("http")) {
      try {
        const resp = await fetch("/api/submit", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify(payload)
        });
        if (resp.ok) {
          const j = await resp.json();
          savedServer = true;
          showBanner("Saved directly to server: " + j.saved_path + " (" + doneCount + "/" + orderedTrials.length + " trials).", "#065f46");
        }
      } catch (e) {}
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], {type: "application/json"});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = raterId + "_2afc_responses.json";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    if (!savedServer) {
      showBanner("Downloaded " + raterId + "_2afc_responses.json (" + doneCount + "/" + orderedTrials.length + " trials). Place it in responses/ for scoring.", "#1e3a8a");
    }
  };

  document.addEventListener("keydown", function(ev) {
    if (document.activeElement === customInp) return;
    const k = ev.key.toLowerCase();
    if (k === "q") pick("photorealism", "A");
    else if (k === "w") pick("photorealism", "TIE");
    else if (k === "e") pick("photorealism", "B");
    else if (k === "a") pick("faithfulness", "A");
    else if (k === "s") pick("faithfulness", "TIE");
    else if (k === "d") pick("faithfulness", "B");
    else if (ev.key === "ArrowLeft") step(-1);
    else if (ev.key === "ArrowRight") step(1);
    else if (ev.key === "Escape") document.getElementById("zoomModal").style.display = "none";
  });

  jumpUnanswered(true);
  render();
})();
</script>
</body>
</html>
"""


def _save_uniform_photo_jpeg(src: Path, dst: Path, resolution: int = 512) -> None:
    img = Image.open(src).convert("RGB")
    if img.size != (resolution, resolution):
        img = img.resize((resolution, resolution), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, format="JPEG", quality=92, optimize=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build blinded 2AFC human preference packet and secret answer key.")
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifests/fscoco_eval_cohort.jsonl"))
    parser.add_argument("--data-root", type=Path, default=Path("data/fs_coco"))
    parser.add_argument("--out-root", type=Path, default=Path("/data/user_storage/ishaan/sketchbelief/human_eval_2afc"))
    parser.add_argument("--n-sketches", type=int, default=50)
    parser.add_argument("--repeats-per-contrast", type=int, default=2, help="Mirrored intra-rater consistency trials per contrast")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_dirs: Dict[str, Path] = {
        "M0_sd15": Path("artifacts/runs/baseline_target_attempt"),
        "S3_sd15": Path("/data/user_storage/ishaan/sketchbelief/runs_final/G0_match_sd15_s3"),
        "G0_match_sd15": Path("/data/user_storage/ishaan/sketchbelief/runs_final/G0_match_sd15_s3"),
        "G4_full_sd15": Path("/data/user_storage/ishaan/sketchbelief/runs_final/G4_full_sd15_s3"),
        "X_S3_sdxl": Path("/data/user_storage/ishaan/sketchbelief/runs_final/X_S3_sdxl_clip_l14_scene_map"),
    }
    for mkey, rdir in run_dirs.items():
        if not (rdir / "images").is_dir():
            raise FileNotFoundError(f"Missing generated images directory for {mkey}: {rdir / 'images'}")

    all_recs = read_manifest(args.manifest)
    cohort = select_stratified_sketch_cohort(all_recs, n_sketches=args.n_sketches, seed=args.seed)
    print(f"Selected author-stratified cohort of {len(cohort)} sketches across {len({r.author_id for r in cohort})} authors.", flush=True)

    packet_dir = args.out_root / "rater_packet"
    stim_dir = packet_dir / "stimuli"
    resp_dir = args.out_root / "responses"
    if packet_dir.exists():
        shutil.rmtree(packet_dir)
    stim_dir.mkdir(parents=True, exist_ok=True)
    resp_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    raw_trials: List[Dict[str, Any]] = []

    # Cache rendered 512x512 black-on-white input sketches by opaque sketch token
    sketch_rel_map: Dict[str, str] = {}
    for rec in cohort:
        sk_tok = make_opaque_token(args.seed, f"sketch::{rec.sample_id}")
        rel_sk = f"stimuli/sk_{sk_tok}.png"
        sk_img, _, _ = preprocess_sketch(
            args.data_root / rec.sketch_path,
            resolution=args.resolution,
            line_polarity="black_on_white",
            pad_mode="letterbox",
            source_polarity="auto",
        )
        sk_img.save(packet_dir / rel_sk)
        sketch_rel_map[rec.sample_id] = rel_sk

    # Build balanced 50/50 Left/Right trials for each contrast + mirrored consistency repeats
    for c_idx, cinfo in enumerate(PRESPECIFIED_CONTRASTS):
        cid = cinfo["contrast_id"]
        m_tgt = cinfo["model_target"]
        m_base = cinfo["model_baseline"]

        # Exact 50/50 Left/Right assignment across the N sketches
        n_c = len(cohort)
        target_on_left = np.array([True] * (n_c // 2) + [False] * (n_c - n_c // 2), dtype=bool)
        rng.shuffle(target_on_left)

        contrast_primary_records: List[Dict[str, Any]] = []
        for s_i, rec in enumerate(cohort):
            sid = str(rec.sample_id)
            tgt_left = bool(target_on_left[s_i])
            model_a = m_tgt if tgt_left else m_base
            model_b = m_base if tgt_left else m_tgt

            tok = make_opaque_token(args.seed, f"primary::{cid}::{sid}")
            rel_a = f"stimuli/{tok}_A.jpg"
            rel_b = f"stimuli/{tok}_B.jpg"
            _save_uniform_photo_jpeg(run_dirs[model_a] / "images" / f"{sid}__seed0.png", packet_dir / rel_a, args.resolution)
            _save_uniform_photo_jpeg(run_dirs[model_b] / "images" / f"{sid}__seed0.png", packet_dir / rel_b, args.resolution)

            entry = {
                "internal_key": f"{cid}__{sid}",
                "contrast_id": cid,
                "sample_id": sid,
                "author_id": str(rec.author_id),
                "sketch_rel": sketch_rel_map[sid],
                "option_a_rel": rel_a,
                "option_b_rel": rel_b,
                "option_a_model": model_a,
                "option_b_model": model_b,
                "is_repeat_check": False,
                "primary_internal_key": None,
                "swapped_vs_primary": False,
            }
            contrast_primary_records.append(entry)
            raw_trials.append(entry)

        # Select `repeats_per_contrast` sketches for mirrored Left/Right intra-rater consistency checks
        if args.repeats_per_contrast > 0:
            rep_indices = rng.choice(len(contrast_primary_records), size=min(args.repeats_per_contrast, len(contrast_primary_records)), replace=False)
            for r_i in sorted(int(x) for x in rep_indices):
                orig = contrast_primary_records[r_i]
                sid = orig["sample_id"]
                # Swap Option A and Option B!
                model_a = orig["option_b_model"]
                model_b = orig["option_a_model"]
                tok = make_opaque_token(args.seed, f"repeat::{cid}::{sid}::{c_idx}")
                rel_a = f"stimuli/{tok}_A.jpg"
                rel_b = f"stimuli/{tok}_B.jpg"
                _save_uniform_photo_jpeg(run_dirs[model_a] / "images" / f"{sid}__seed0.png", packet_dir / rel_a, args.resolution)
                _save_uniform_photo_jpeg(run_dirs[model_b] / "images" / f"{sid}__seed0.png", packet_dir / rel_b, args.resolution)
                raw_trials.append(
                    {
                        "internal_key": f"REPEAT__{cid}__{sid}",
                        "contrast_id": cid,
                        "sample_id": sid,
                        "author_id": orig["author_id"],
                        "sketch_rel": orig["sketch_rel"],
                        "option_a_rel": rel_a,
                        "option_b_rel": rel_b,
                        "option_a_model": model_a,
                        "option_b_model": model_b,
                        "is_repeat_check": True,
                        "primary_internal_key": orig["internal_key"],
                        "swapped_vs_primary": True,
                    }
                )

    # Shuffle master order and assign sequential anonymous IDs T001..TNNN
    perm = rng.permutation(len(raw_trials))
    shuffled = [raw_trials[int(i)] for i in perm]
    internal_to_tid: Dict[str, str] = {}
    for idx_t, item in enumerate(shuffled, start=1):
        tid = f"T{idx_t:03d}"
        item["trial_id"] = tid
        internal_to_tid[item["internal_key"]] = tid

    blinded_trials: List[Dict[str, str]] = []
    answer_key_trials: List[Dict[str, Any]] = []
    for item in shuffled:
        blinded_trials.append(
            {
                "trial_id": item["trial_id"],
                "sketch": item["sketch_rel"],
                "option_a": item["option_a_rel"],
                "option_b": item["option_b_rel"],
            }
        )
        answer_key_trials.append(
            {
                "trial_id": item["trial_id"],
                "contrast_id": item["contrast_id"],
                "sample_id": item["sample_id"],
                "author_id": item["author_id"],
                "option_a_model": item["option_a_model"],
                "option_b_model": item["option_b_model"],
                "is_repeat_check": item["is_repeat_check"],
                "primary_trial_id": internal_to_tid[item["primary_internal_key"]] if item["primary_internal_key"] else None,
                "swapped_vs_primary": item["swapped_vs_primary"],
            }
        )

    study_id = f"sketchbelief_2afc_n{len(cohort)}_s{args.seed}"
    blinded_payload = {
        "study_id": study_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "resolution": args.resolution,
        "total_trials": len(blinded_trials),
        "trials": blinded_trials,
    }
    (packet_dir / "trials_blinded.js").write_text(
        "window.BLINDED_PACKET = " + json.dumps(blinded_payload, indent=2) + ";\n",
        encoding="utf-8",
    )
    (packet_dir / "index.html").write_text(HTML_TEMPLATE, encoding="utf-8")

    readme_raters = (
        "# SketchBelief — Blinded 2AFC Human Evaluation Packet\n\n"
        "## Quick Start (Takes ~10–12 minutes)\n"
        "1. **Option A (Offline / Any Laptop):** Unzip this folder and double-click `index.html` in Chrome, Firefox, or Safari.\n"
        "2. **Option B (Cluster Web Server):** Run `.venv/bin/python scripts/serve_human_eval.py --port 8765` and open `http://localhost:8765`.\n"
        "3. Select your **Rater ID** (`ishaan`, `michael`, `sean`) in the top-right dropdown.\n"
        "4. On each trial, judge **Photorealism** (`Q` = A, `W` = Tie, `E` = B) and **Sketch Faithfulness** (`A` = A, `S` = Tie, `D` = B; auto-advances!).\n"
        "5. Progress saves automatically in your browser. When finished (`156 / 156`), click **Save / Export JSON** and drop `{rater_id}_2afc_responses.json` into `/data/user_storage/ishaan/sketchbelief/human_eval_2afc/responses/`.\n"
    )
    (packet_dir / "README_RATERS.md").write_text(readme_raters, encoding="utf-8")

    # Save secret answer key STRICTLY outside `rater_packet/`
    answer_key = {
        "study_id": study_id,
        "created_utc": blinded_payload["created_utc"],
        "seed": args.seed,
        "n_sketches": len(cohort),
        "repeats_per_contrast": args.repeats_per_contrast,
        "total_trials": len(answer_key_trials),
        "contrasts": PRESPECIFIED_CONTRASTS,
        "trials": answer_key_trials,
    }
    key_path = args.out_root / "answer_key_SECRET.json"
    key_path.write_text(json.dumps(answer_key, indent=2), encoding="utf-8")

    # Package portable zip archive of `rater_packet/` ONLY (never includes answer_key_SECRET.json!)
    zip_path = args.out_root / "sketchbelief_2afc_rater_packet.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in sorted(packet_dir.rglob("*")):
            if fpath.is_file():
                zf.write(fpath, arcname=str(Path("sketchbelief_2afc_rater_packet") / fpath.relative_to(packet_dir)))

    zip_mb = zip_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Built blinded packet ({len(blinded_trials)} trials) at: {packet_dir}", flush=True)
    print(f"Portable offline zip ({zip_mb:.1f} MB): {zip_path}", flush=True)
    print(f"Secret answer key (excluded from packet/zip): {key_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
