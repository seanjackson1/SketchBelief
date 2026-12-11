"""Deterministic sketch/image preprocessing and sequential stroke prefix extraction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps


LinePolarity = Literal["white_on_black", "black_on_white"]
PadMode = Literal["letterbox", "center_crop", "stretch"]


@dataclass(frozen=True)
class CoordinateTransform:
    """Reversible geometric and polarity transform metadata for a preprocessed image."""

    orig_width: int
    orig_height: int
    target_resolution: int
    pad_mode: str
    scale: float
    pad_left: int
    pad_top: int
    crop_left: int
    crop_top: int
    line_polarity: str
    polarity_inverted: bool
    resample_filter: str


def _detect_black_on_white(arr_gray: np.ndarray) -> bool:
    """Heuristic: a white-background sketch has median luminance > 127."""
    return float(np.median(arr_gray)) > 127.0


def _resize_and_pad(
    img: Image.Image,
    resolution: int,
    pad_mode: PadMode,
    fill_value: Tuple[int, int, int],
) -> Tuple[Image.Image, float, int, int, int, int]:
    """Resize RGB image to square resolution using specified padding/cropping mode."""
    orig_w, orig_h = img.size
    if resolution <= 0:
        raise ValueError(f"Resolution must be positive, got {resolution}")

    resample = Image.Resampling.BICUBIC
    if pad_mode == "stretch":
        resized = img.resize((resolution, resolution), resample=resample)
        return resized, resolution / float(max(orig_w, orig_h)), 0, 0, 0, 0

    if pad_mode == "letterbox":
        scale = resolution / float(max(orig_w, orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = img.resize((new_w, new_h), resample=resample)
        canvas = Image.new("RGB", (resolution, resolution), color=fill_value)
        pad_left = (resolution - new_w) // 2
        pad_top = (resolution - new_h) // 2
        canvas.paste(resized, (pad_left, pad_top))
        return canvas, scale, pad_left, pad_top, 0, 0

    if pad_mode == "center_crop":
        scale = resolution / float(min(orig_w, orig_h))
        new_w = max(resolution, int(round(orig_w * scale)))
        new_h = max(resolution, int(round(orig_h * scale)))
        resized = img.resize((new_w, new_h), resample=resample)
        crop_left = (new_w - resolution) // 2
        crop_top = (new_h - resolution) // 2
        cropped = resized.crop((crop_left, crop_top, crop_left + resolution, crop_top + resolution))
        return cropped, scale, 0, 0, crop_left, crop_top

    raise ValueError(f"Unsupported pad_mode: {pad_mode}")


def preprocess_sketch(
    image: Image.Image | str | Path,
    resolution: int = 512,
    line_polarity: LinePolarity = "white_on_black",
    pad_mode: PadMode = "letterbox",
    binarize_threshold: Optional[float] = None,
    source_polarity: Literal["auto", "white_on_black", "black_on_white"] = "auto",
) -> Tuple[Image.Image, torch.Tensor, CoordinateTransform]:
    """Normalize sketch line polarity, geometry, channels, and range [0, 1].

    ControlNet Scribble models expect white strokes on a black background (3-channel RGB).
    """
    pil_img = Image.open(image) if not isinstance(image, Image.Image) else image
    gray = ImageOps.grayscale(pil_img)
    orig_w, orig_h = gray.size
    arr = np.asarray(gray, dtype=np.uint8)

    if source_polarity == "auto":
        is_black_on_white = _detect_black_on_white(arr)
    else:
        is_black_on_white = source_polarity == "black_on_white"

    want_white_on_black = line_polarity == "white_on_black"
    polarity_inverted = is_black_on_white == want_white_on_black
    if polarity_inverted:
        arr = 255 - arr

    if binarize_threshold is not None:
        thresh = int(round(binarize_threshold * 255.0)) if binarize_threshold <= 1.0 else int(binarize_threshold)
        if want_white_on_black:
            arr = np.where(arr >= thresh, 255, 0).astype(np.uint8)
        else:
            arr = np.where(arr <= thresh, 0, 255).astype(np.uint8)

    rgb_img = Image.fromarray(arr, mode="L").convert("RGB")
    fill_val = (0, 0, 0) if want_white_on_black else (255, 255, 255)
    out_img, scale, pad_left, pad_top, crop_left, crop_top = _resize_and_pad(
        rgb_img, resolution=resolution, pad_mode=pad_mode, fill_value=fill_val
    )

    tensor = torch.from_numpy(np.asarray(out_img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
    transform = CoordinateTransform(
        orig_width=orig_w,
        orig_height=orig_h,
        target_resolution=resolution,
        pad_mode=pad_mode,
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
        crop_left=crop_left,
        crop_top=crop_top,
        line_polarity=line_polarity,
        polarity_inverted=polarity_inverted,
        resample_filter="BICUBIC",
    )
    return out_img, tensor, transform


def preprocess_reference_image(
    image: Image.Image | str | Path,
    resolution: int = 512,
    pad_mode: PadMode = "letterbox",
) -> Tuple[Image.Image, torch.Tensor, CoordinateTransform]:
    """Preprocess evaluation reference photo with consistent geometry (evaluation only)."""
    pil_img = Image.open(image) if not isinstance(image, Image.Image) else image
    rgb = pil_img.convert("RGB")
    orig_w, orig_h = rgb.size
    out_img, scale, pad_left, pad_top, crop_left, crop_top = _resize_and_pad(
        rgb, resolution=resolution, pad_mode=pad_mode, fill_value=(0, 0, 0)
    )
    tensor = torch.from_numpy(np.asarray(out_img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
    transform = CoordinateTransform(
        orig_width=orig_w,
        orig_height=orig_h,
        target_resolution=resolution,
        pad_mode=pad_mode,
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
        crop_left=crop_left,
        crop_top=crop_top,
        line_polarity="natural_rgb",
        polarity_inverted=False,
        resample_filter="BICUBIC",
    )
    return out_img, tensor, transform


def load_stroke_data(stroke_path: str | Path) -> Dict[str, Any]:
    """Load raw sequential stroke JSON preserving exact stroke ordering and coordinates."""
    path = Path(stroke_path)
    if not path.exists():
        raise FileNotFoundError(f"Stroke file not found: {path}")
    if path.suffix.lower() != ".json":
        raise ValueError(f"Only structured .json stroke logs are supported by load_stroke_data, got {path.suffix}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        payload = {"width": 512, "height": 512, "strokes": payload}
    if "strokes" not in payload or not isinstance(payload["strokes"], list):
        raise ValueError(f"Invalid stroke JSON format in {path}: missing 'strokes' list")
    return payload


def extract_stroke_prefix(
    stroke_data: Optional[Dict[str, Any]],
    prefix_fraction: float,
) -> Dict[str, Any]:
    """Extract a strict prefix of sequential strokes without peeking at future strokes.

    Refuses to infer temporal stroke order from raster images.
    """
    if stroke_data is None:
        raise ValueError(
            "Cannot infer temporal stroke prefixes from a raster-only sketch without sequential stroke_data."
        )
    if not (0.0 < prefix_fraction <= 1.0):
        raise ValueError(f"prefix_fraction must be in (0, 1], got {prefix_fraction}")

    strokes: Sequence[Sequence[Sequence[float]]] = stroke_data.get("strokes", [])
    total_strokes = len(strokes)
    if total_strokes == 0:
        raise ValueError("Stroke data contains zero strokes")

    keep_count = max(1, int(np.ceil(total_strokes * prefix_fraction)))
    # Deep copy only the prefix strokes so future strokes are strictly inaccessible.
    prefix_strokes = [[list(pt) for pt in stroke] for stroke in strokes[:keep_count]]
    return {
        "width": int(stroke_data.get("width", 512)),
        "height": int(stroke_data.get("height", 512)),
        "prefix_fraction": float(prefix_fraction),
        "kept_strokes": keep_count,
        "total_strokes": total_strokes,
        "strokes": prefix_strokes,
    }


def render_strokes_to_image(
    stroke_data: Dict[str, Any],
    line_width: int = 3,
    white_on_black: bool = False,
) -> Image.Image:
    """Render sequential strokes to an RGB PIL image preserving coordinate space."""
    width = int(stroke_data.get("width", 512))
    height = int(stroke_data.get("height", 512))
    bg = (0, 0, 0) if white_on_black else (255, 255, 255)
    fg = (255, 255, 255) if white_on_black else (0, 0, 0)
    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)
    for stroke in stroke_data.get("strokes", []):
        pts = [(float(pt[0]), float(pt[1])) for pt in stroke]
        if len(pts) == 1:
            x, y = pts[0]
            r = max(1.0, line_width / 2.0)
            draw.ellipse([x - r, y - r, x + r, y + r], fill=fg)
        elif len(pts) >= 2:
            draw.line(pts, fill=fg, width=line_width, joint="curve")
    return img
