"""Deterministic synthetic fixture generator for offline pipeline verification ONLY.

Never use synthetic_fixture outputs as reported target-task results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .manifest import ManifestRecord, write_manifest
from .preprocessing import render_strokes_to_image


_SCENE_SPECS: List[Dict[str, Any]] = [
    {
        "category": "house_tree",
        "caption": "a small house next to a leafy tree on a sunny day",
        "ambiguity_bucket": "low",
        "belief_probs": {"house": 0.86, "tree": 0.10, "barn": 0.04},
        "colors": {"bg": (228, 240, 250), "fg": (195, 95, 70), "acc": (60, 145, 75)},
        "strokes": [
            [[110, 260], [110, 410], [270, 410], [270, 260], [110, 260]],
            [[95, 260], [190, 175], [285, 260]],
            [[165, 410], [165, 325], [215, 325], [215, 410]],
            [[375, 410], [375, 285]],
            [[325, 285], [315, 215], [375, 175], [435, 215], [425, 285], [325, 285]],
        ],
    },
    {
        "category": "sailboat_water",
        "caption": "a sailboat gliding across calm blue ocean waves",
        "ambiguity_bucket": "low",
        "belief_probs": {"sailboat": 0.84, "ocean": 0.12, "kayak": 0.04},
        "colors": {"bg": (200, 232, 248), "fg": (235, 235, 230), "acc": (55, 115, 185)},
        "strokes": [
            [[130, 340], [380, 340], [340, 405], [170, 405], [130, 340]],
            [[250, 340], [250, 130]],
            [[250, 145], [355, 315], [250, 315]],
            [[60, 425], [160, 412], [260, 428], [360, 414], [460, 425]],
        ],
    },
    {
        "category": "mountain_sun",
        "caption": "snowy mountain peaks under a bright morning sun",
        "ambiguity_bucket": "medium",
        "belief_probs": {"mountain": 0.58, "tent": 0.27, "pyramid": 0.15},
        "colors": {"bg": (245, 226, 195), "fg": (110, 120, 145), "acc": (245, 190, 65)},
        "strokes": [
            [[60, 405], [185, 190], [305, 405]],
            [[210, 405], [345, 155], [455, 405]],
            [[385, 115], [410, 95], [435, 115], [410, 135], [385, 115]],
        ],
    },
    {
        "category": "bicycle",
        "caption": "a parked bicycle on a cobblestone street",
        "ambiguity_bucket": "medium",
        "belief_probs": {"bicycle": 0.62, "motorcycle": 0.24, "glasses": 0.14},
        "colors": {"bg": (232, 228, 220), "fg": (70, 95, 135), "acc": (180, 105, 75)},
        "strokes": [
            [[95, 340], [135, 285], [185, 305], [185, 365], [135, 390], [95, 340]],
            [[315, 340], [355, 285], [405, 305], [405, 365], [355, 390], [315, 340]],
            [[140, 340], [240, 340], [315, 240], [205, 240], [140, 340]],
            [[315, 240], [360, 340]],
        ],
    },
    {
        "category": "ambiguous_arch",
        "caption": "a stone bridge over a quiet river or tunnel entrance",
        "ambiguity_bucket": "high",
        "belief_probs": {"bridge": 0.36, "tunnel": 0.34, "rainbow": 0.30},
        "colors": {"bg": (215, 225, 210), "fg": (135, 120, 105), "acc": (80, 130, 160)},
        "strokes": [
            [[90, 360], [160, 210], [256, 175], [352, 210], [422, 360]],
            [[155, 360], [200, 260], [256, 240], [312, 260], [357, 360]],
        ],
    },
    {
        "category": "ambiguous_oval",
        "caption": "a hot air balloon floating above clouds or a tree",
        "ambiguity_bucket": "high",
        "belief_probs": {"balloon": 0.35, "tree": 0.33, "lollipop": 0.32},
        "colors": {"bg": (210, 230, 245), "fg": (215, 110, 85), "acc": (245, 245, 245)},
        "strokes": [
            [[195, 195], [256, 125], [317, 195], [295, 275], [217, 275], [195, 195]],
            [[240, 315], [272, 315], [272, 355], [240, 355], [240, 315]],
        ],
    },
]


def _render_synthetic_reference(
    spec: Dict[str, Any],
    strokes: List[List[List[float]]],
    seed_offset: int,
    size: int = 512,
) -> Image.Image:
    """Create a deterministic paired color reference image aligned to the synthetic sketch."""
    rng = np.random.default_rng(1000 + seed_offset)
    bg = np.array(spec["colors"]["bg"], dtype=np.float32)
    acc = np.array(spec["colors"]["acc"], dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    grad = (yy / float(size))[:, :, None]
    arr = bg[None, None, :] * (1.0 - 0.25 * grad) + acc[None, None, :] * (0.25 * grad)
    noise = rng.normal(0.0, 4.0, size=(size, size, 3))
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    fg = tuple(spec["colors"]["fg"])
    for stroke in strokes:
        pts = [(float(p[0]), float(p[1])) for p in stroke]
        if len(pts) >= 3:
            draw.polygon(pts, fill=fg, outline=(45, 45, 45))
        elif len(pts) == 2:
            draw.line(pts, fill=fg, width=10)
    return img


def generate_synthetic_fixture_dataset(
    out_dir: str | Path,
    n_samples: int = 16,
    seed: int = 42,
) -> Tuple[Path, List[ManifestRecord]]:
    """Generate deterministic synthetic sketch/image/caption/stroke fixtures for testing."""
    root = Path(out_dir)
    sketches_dir = root / "sketches"
    images_dir = root / "images"
    strokes_dir = root / "strokes"
    manifests_dir = root / "manifests"
    for d in (sketches_dir, images_dir, strokes_dir, manifests_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    records: List[ManifestRecord] = []

    for idx in range(n_samples):
        spec = _SCENE_SPECS[idx % len(_SCENE_SPECS)]
        dx = float(rng.integers(-18, 19))
        dy = float(rng.integers(-18, 19))
        jittered_strokes: List[List[List[float]]] = []
        for s_idx, stroke in enumerate(spec["strokes"]):
            j_stroke = []
            for p_idx, (x, y) in enumerate(stroke):
                jx = float(np.clip(x + dx + rng.normal(0.0, 1.5), 24.0, 488.0))
                jy = float(np.clip(y + dy + rng.normal(0.0, 1.5), 24.0, 488.0))
                j_stroke.append([round(jx, 2), round(jy, 2), round(float(s_idx * 0.5 + p_idx * 0.05), 3), 1])
            jittered_strokes.append(j_stroke)

        sample_id = f"syn_{idx:04d}_{spec['category']}"
        group_id = f"syn_grp_{idx:04d}"
        stroke_payload = {"width": 512, "height": 512, "strokes": jittered_strokes}
        stroke_path = strokes_dir / f"{sample_id}.json"
        stroke_path.write_text(json.dumps(stroke_payload, indent=2), encoding="utf-8")

        sketch_img = render_strokes_to_image(stroke_payload, line_width=4, white_on_black=False)
        sketch_path = sketches_dir / f"{sample_id}.png"
        sketch_img.save(sketch_path)

        ref_img = _render_synthetic_reference(spec, jittered_strokes, seed_offset=idx)
        image_path = images_dir / f"{sample_id}.png"
        ref_img.save(image_path)

        split = "train" if idx < int(n_samples * 0.5) else "eval"
        author_id = f"author_{split}_{idx % 4}"
        rec = ManifestRecord(
            sample_id=sample_id,
            dataset="synthetic_fixture",
            split=split,
            sketch_path=str(sketch_path.relative_to(root)),
            image_path=str(image_path.relative_to(root)),
            captions=[spec["caption"]],
            stroke_path=str(stroke_path.relative_to(root)),
            group_id=group_id,
            author_id=author_id,
            metadata={
                "category": spec["category"],
                "ambiguity_bucket": spec["ambiguity_bucket"],
                "oracle_concept_probs": spec["belief_probs"],
                "is_synthetic_fixture": True,
            },
        )
        records.append(rec)

    all_manifest_path = manifests_dir / "all_synthetic.jsonl"
    write_manifest(records, all_manifest_path)

    eval_records = [r for r in records if r.split == "eval"]
    smoke_records = [r.model_copy(update={"split": "smoke"}) for r in eval_records[: min(6, len(eval_records))]]
    write_manifest(eval_records, manifests_dir / "eval_synthetic.jsonl")
    write_manifest(smoke_records, manifests_dir / "smoke_synthetic.jsonl")
    return all_manifest_path, records
