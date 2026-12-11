#!/usr/bin/env python3
"""Download and materialize FS-COCO, SEVA, and required model checkpoints.

Run once outside the offline sandbox:
    .venv/bin/python scripts/download_all_assets.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import sys
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import requests
import torch
from PIL import Image, ImageDraw


USER_AGENT = "SketchBelief-Research/1.0"
COCODATASET_BASES = [
    "http://images.cocodataset.org/train2017",
    "http://images.cocodataset.org/val2017",
    "http://images.cocodataset.org/test2017",
]


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            dest_resolved = dest_dir.resolve()
            for member in tf.getmembers():
                target = (dest_dir / member.name).resolve()
                if not str(target).startswith(str(dest_resolved)):
                    raise RuntimeError(f"Unsafe tar member path: {member.name}")
            tf.extractall(dest_dir)


def _download_stream(url: str, dest: Path, timeout: int = 60) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(
            url,
            stream=True,
            timeout=timeout,
            allow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        ) as resp:
            if resp.status_code != 200:
                print(f"[download] HTTP {resp.status_code} for {url}")
                return False
            ctype = resp.headers.get("Content-Type", "").lower()
            total = int(resp.headers.get("Content-Length") or 0)
            if "text/html" in ctype and dest.suffix in {".gz", ".zip", ".tar", ".tgz"}:
                print(f"[download] Received HTML instead of archive from {url}")
                return False
            written = 0
            with tmp_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        written += len(chunk)
                        if written % (100 * 1024 * 1024) < len(chunk):
                            mb = written / (1024 * 1024)
                            tot_mb = total / (1024 * 1024) if total else 0
                            print(f"  downloaded {mb:.1f} MiB" + (f" / {tot_mb:.1f} MiB" if tot_mb else ""))
            tmp_path.replace(dest)
            print(f"[download] Saved {dest} ({written / (1024**2):.2f} MiB)")
            return True
    except Exception as exc:
        print(f"[download] Failed {url}: {exc}")
        if tmp_path.exists():
            tmp_path.unlink()
        return False


def _is_valid_archive(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    return tarfile.is_tarfile(path) or zipfile.is_zipfile(path)


def _fetch_fscoco_archive(dl_dir: Path) -> Optional[Path]:
    archive = dl_dir / "fscoco.tar.gz"
    if _is_valid_archive(archive):
        print(f"[fs-coco] Reusing existing valid archive at {archive}")
        return archive

    # 1. Official CVSSP HTTP/HTTPS mirror
    for url in [
        "https://cvssp.org/data/fscoco/fscoco.tar.gz",
        "http://cvssp.org/data/fscoco/fscoco.tar.gz",
    ]:
        print(f"[fs-coco] Trying CVSSP URL {url}...")
        if _download_stream(url, archive, timeout=15) and _is_valid_archive(archive):
            return archive
        if archive.exists() and not _is_valid_archive(archive):
            archive.unlink()

    # 2. Official Google Drive mirror (from pinakinathc/fscoco README)
    print("[fs-coco] Trying Google Drive official backup (1sjWoONedi9PBK4aQFNJUEL7diFJ7FyIN)...")
    try:
        import gdown

        out = gdown.download(
            id="1sjWoONedi9PBK4aQFNJUEL7diFJ7FyIN",
            output=str(archive),
            quiet=False,
            resume=True,
            retries=2,
        )
        if out and _is_valid_archive(archive):
            print(f"[fs-coco] Downloaded from Google Drive: {archive}")
            return archive
    except Exception as exc:
        print(f"[fs-coco] Google Drive failed: {exc}")
        if archive.exists() and not _is_valid_archive(archive):
            archive.unlink()

    # 3. Official Hugging Face dataset repo (if user token already has gated access)
    print("[fs-coco] Trying pinakinathc/fscoco on Hugging Face...")
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id="pinakinathc/fscoco",
            filename="fscoco.tar.gz",
            repo_type="dataset",
        )
        shutil.copy2(cached, archive)
        if _is_valid_archive(archive):
            return archive
    except Exception as exc:
        print(f"[fs-coco] pinakinathc/fscoco failed: {exc}")

    return None


def _convert_stroke_file(src_path: Path, dst_json: Path, width: int = 512, height: int = 512) -> Optional[Path]:
    """Convert .npy / .json / .txt / .svg stroke representations into canonical JSON."""
    dst_json.parent.mkdir(parents=True, exist_ok=True)
    if dst_json.exists():
        return dst_json
    try:
        suffix = src_path.suffix.lower()
        strokes: List[List[List[float]]] = []
        if suffix == ".npy":
            arr = np.load(src_path, allow_pickle=True)
            if isinstance(arr, np.ndarray) and arr.dtype == object:
                for st in arr.tolist():
                    pts = []
                    for pt in st:
                        vals = [float(v) for v in pt]
                        while len(vals) < 4:
                            vals.append(1.0 if len(vals) == 3 else 0.0)
                        pts.append(vals[:4])
                    if pts:
                        strokes.append(pts)
            elif isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[1] >= 2:
                # Sequence format: [x, y, pen_up/pen_state, ...] or [dx, dy, ...]
                cur: List[List[float]] = []
                for idx, row in enumerate(arr.tolist()):
                    x, y = float(row[0]), float(row[1])
                    pen = float(row[2]) if len(row) > 2 else 0.0
                    t = float(row[3]) if len(row) > 3 else float(idx) * 0.01
                    cur.append([x, y, t, 1.0])
                    if pen > 0.5 and cur:
                        strokes.append(cur)
                        cur = []
                if cur:
                    strokes.append(cur)
        elif suffix == ".json":
            payload = json.loads(src_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "strokes" in payload:
                shutil.copy2(src_path, dst_json)
                return dst_json
            if isinstance(payload, list):
                for item in payload:
                    if isinstance(item, list) and item and isinstance(item[0], list):
                        strokes.append([[float(v) for v in p[:4]] for p in item])
        elif suffix == ".txt":
            # Common SVG/coordinate text dump
            cur = []
            for idx, line in enumerate(src_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
                parts = [p for p in re.split(r"[\s,]+", line.strip()) if p]
                if not parts:
                    if cur:
                        strokes.append(cur)
                        cur = []
                    continue
                nums = []
                for p in parts:
                    try:
                        nums.append(float(p))
                    except ValueError:
                        pass
                if len(nums) >= 2:
                    cur.append([nums[0], nums[1], float(idx) * 0.01, 1.0])
            if cur:
                strokes.append(cur)
        elif suffix == ".svg":
            text = src_path.read_text(encoding="utf-8", errors="ignore")
            for idx, d_match in enumerate(re.finditer(r'd="([^"]+)"', text)):
                coords = re.findall(r"(-?\d+(?:\.\d+)?)[,\s]+(-?\d+(?:\.\d+)?)", d_match.group(1))
                pts = [[float(x), float(y), float(idx + i * 0.01), 1.0] for i, (x, y) in enumerate(coords)]
                if pts:
                    strokes.append(pts)

        if not strokes:
            return None

        # Normalize stroke coordinates to [0, width/height] if stored in [0, 1]
        max_coord = max(max(abs(p[0]), abs(p[1])) for s in strokes for p in s)
        if 0 < max_coord <= 1.5:
            strokes = [[[p[0] * width, p[1] * height, p[2], p[3]] for p in s] for s in strokes]

        dst_json.write_text(
            json.dumps({"width": width, "height": height, "strokes": strokes}),
            encoding="utf-8",
        )
        return dst_json
    except Exception:
        return None


import threading

_TLS = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT})
        _TLS.session = sess
    return sess


def _download_coco_image(coco_id_str: str, dest_path: Path) -> bool:
    if dest_path.exists() and dest_path.stat().st_size > 500:
        return True
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    digits = re.sub(r"\D", "", coco_id_str)
    if not digits:
        return False
    padded = digits.zfill(12)
    sess = _get_session()
    urls = [f"{base}/{padded}.jpg" for base in COCODATASET_BASES]
    for url in urls:
        try:
            r = sess.get(url, timeout=20)
            if r.status_code == 200 and len(r.content) > 1000:
                dest_path.write_bytes(r.content)
                return True
        except Exception:
            continue
    return False


def _materialize_fscoco_from_extracted(raw_dir: Path, out_root: Path) -> Dict[str, Any]:
    """Inspect extracted FS-COCO files and build canonical annotations.jsonl."""
    all_files = [p for p in raw_dir.rglob("*") if p.is_file()]
    by_ext: Dict[str, int] = {}
    top_dirs = sorted({str(p.relative_to(raw_dir).parts[0]) for p in all_files})
    for p in all_files:
        by_ext[p.suffix.lower()] = by_ext.get(p.suffix.lower(), 0) + 1
    print(f"[fs-coco] Extracted {len(all_files)} files; top entries={top_dirs[:20]}; exts={by_ext}")

    # Find raster sketches, captions/text, images, vectors, split metadata
    img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    vec_exts = {".npy", ".json", ".svg"}

    def _modality_key(path: Path) -> Tuple[str, Optional[str], str]:
        """Return (unique_key, inferred_author, coco_stem) stripping top modality folder."""
        rel_parts = path.relative_to(raw_dir).parts
        # Find modality dir index (e.g. raster_sketches/1/00001.png -> tail ['1', '00001'])
        tail_parts = list(rel_parts)
        for idx, part in enumerate(rel_parts[:-1]):
            pl = part.lower()
            if any(k in pl for k in ["raster", "sketch", "photo", "image", "coco", "text", "caption", "vector"]):
                tail_parts = list(rel_parts[idx + 1 :])
        # Remove split folder if present at head of tail_parts
        if len(tail_parts) >= 2 and tail_parts[0].lower() in {"train", "training", "test", "eval", "val", "dev"}:
            tail_parts = tail_parts[1:]
        coco_stem = path.stem
        author = None
        if len(tail_parts) >= 2:
            author = tail_parts[-2]
            key = f"{author}_{coco_stem}"
        else:
            key = coco_stem
            if "_" in coco_stem and coco_stem.split("_")[0].isdigit():
                author = coco_stem.split("_")[0]
        return key, author, coco_stem

    sketch_candidates: Dict[str, Tuple[Path, Optional[str], str]] = {}
    photo_candidates: Dict[str, Path] = {}
    caption_files: Dict[str, Path] = {}
    vector_candidates: Dict[str, Path] = {}

    for p in all_files:
        rel_lower = str(p.relative_to(raw_dir)).lower()
        key, author, coco_stem = _modality_key(p)
        ext = p.suffix.lower()
        if "vector" in rel_lower and ext in vec_exts.union({".txt"}):
            vector_candidates[key] = p
            vector_candidates.setdefault(coco_stem, p)
        elif ("raster" in rel_lower or "sketch" in rel_lower) and ext in img_exts:
            sketch_candidates[key] = (p, author, coco_stem)
        elif ("image" in rel_lower or "photo" in rel_lower or "coco" in rel_lower) and ext in img_exts:
            photo_candidates[key] = p
            photo_candidates.setdefault(coco_stem, p)
        elif ("text" in rel_lower or "caption" in rel_lower) and ext == ".txt":
            caption_files[key] = p
            caption_files.setdefault(coco_stem, p)

    # Extract any nested zip/tar archives found inside raw_dir (some releases nest images.zip / vectors.zip)
    for p in all_files:
        if p.suffix.lower() == ".zip":
            sub_out = raw_dir / f"_unzipped_{p.stem}"
            if not sub_out.exists():
                print(f"[fs-coco] Extracting nested zip {p.name}...")
                try:
                    with zipfile.ZipFile(p, "r") as zf:
                        zf.extractall(sub_out)
                except Exception as exc:
                    print(f"[fs-coco] Nested zip error {p.name}: {exc}")

    # Re-scan after any nested zips
    all_files = [p for p in raw_dir.rglob("*") if p.is_file()]
    if any("_unzipped_" in str(p) for p in all_files):
        for p in all_files:
            if "_unzipped_" not in str(p):
                continue
            rel_lower = str(p.relative_to(raw_dir)).lower()
            key, author, coco_stem = _modality_key(p)
            ext = p.suffix.lower()
            if "vector" in rel_lower and ext in vec_exts.union({".txt"}):
                vector_candidates[key] = p
                vector_candidates.setdefault(coco_stem, p)
            elif ("raster" in rel_lower or "sketch" in rel_lower) and ext in img_exts:
                sketch_candidates[key] = (p, author, coco_stem)
            elif ("image" in rel_lower or "photo" in rel_lower or "coco" in rel_lower) and ext in img_exts:
                photo_candidates[key] = p
                photo_candidates.setdefault(coco_stem, p)
            elif ("text" in rel_lower or "caption" in rel_lower) and ext == ".txt":
                caption_files[key] = p
                caption_files.setdefault(coco_stem, p)

    print(
        f"[fs-coco] Matched raw modalities: sketches={len(sketch_candidates)}, "
        f"photos={len(photo_candidates)}, captions={len(caption_files)}, vectors={len(vector_candidates)}"
    )

    if not sketch_candidates:
        for p in all_files:
            if p.suffix.lower() == ".png":
                key, author, coco_stem = _modality_key(p)
                sketch_candidates[key] = (p, author, coco_stem)

    if not sketch_candidates:
        return {"status": "failed_no_sketches", "top_dirs": top_dirs, "exts": by_ext}

    sk_out = out_root / "sketches"
    im_out = out_root / "images"
    st_out = out_root / "strokes"
    sk_out.mkdir(parents=True, exist_ok=True)
    im_out.mkdir(parents=True, exist_ok=True)
    st_out.mkdir(parents=True, exist_ok=True)

    # Check if there is a master metadata json/csv file
    master_captions: Dict[str, List[str]] = {}
    master_splits: Dict[str, str] = {}
    master_authors: Dict[str, str] = {}
    for p in all_files:
        if p.suffix.lower() in {".json", ".jsonl"} and p.stat().st_size > 10000:
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
                if p.suffix.lower() == ".jsonl":
                    items = [json.loads(line) for line in text.splitlines() if line.strip()]
                else:
                    obj = json.loads(text)
                    items = obj if isinstance(obj, list) else []
                if isinstance(items, list) and items and isinstance(items[0], dict):
                    print(f"[fs-coco] Found metadata list {p.name} ({len(items)} items), keys={list(items[0].keys())[:10]}")
            except Exception:
                pass

    coco_download_tasks: List[Tuple[str, Path]] = []
    prelim: List[Dict[str, Any]] = []

    for key in sorted(sketch_candidates.keys()):
        src_sk, inferred_author, coco_stem = sketch_candidates[key]
        rel_parts = src_sk.relative_to(raw_dir).parts
        author_id: Optional[str] = inferred_author

        split = "train"
        for part in rel_parts:
            pl = part.lower()
            if pl in {"train", "training"}:
                split = "train"
                break
            if pl in {"test", "eval"}:
                split = "eval"
                break
            if pl in {"val", "dev"}:
                split = "dev"
                break

        sample_id = re.sub(r"[^a-zA-Z0-9._-]", "_", key)
        dst_sk = sk_out / f"{sample_id}.png"
        if not dst_sk.exists():
            shutil.copy2(src_sk, dst_sk)

        coco_id = coco_stem.split("_")[-1] if "_" in coco_stem else coco_stem
        src_im = photo_candidates.get(key) or photo_candidates.get(coco_stem) or photo_candidates.get(coco_id)

        dst_im = im_out / f"{sample_id}.jpg"
        if src_im is not None:
            if not dst_im.exists():
                if src_im.suffix.lower() in {".jpg", ".jpeg"}:
                    shutil.copy2(src_im, dst_im)
                else:
                    Image.open(src_im).convert("RGB").save(dst_im, quality=95)
        else:
            coco_download_tasks.append((coco_id, dst_im))

        captions: List[str] = []
        cap_file = caption_files.get(key) or caption_files.get(coco_stem)
        if cap_file is not None:
            cap_text = cap_file.read_text(encoding="utf-8", errors="ignore").strip()
            captions = [line.strip() for line in cap_text.splitlines() if line.strip()]
        elif key in master_captions:
            captions = master_captions[key]
        if not captions:
            captions = ["a freehand scene sketch"]

        stroke_rel: Optional[str] = None
        vec_file = vector_candidates.get(key) or vector_candidates.get(coco_stem)
        if vec_file is not None:
            dst_st = st_out / f"{sample_id}.json"
            sk_w, sk_h = Image.open(src_sk).size
            if _convert_stroke_file(vec_file, dst_st, width=sk_w, height=sk_h):
                stroke_rel = f"strokes/{sample_id}.json"

        prelim.append(
            {
                "sample_id": sample_id,
                "split": master_splits.get(key, split),
                "sketch_path": f"sketches/{sample_id}.png",
                "image_path": f"images/{sample_id}.jpg",
                "captions": captions,
                "stroke_path": stroke_rel,
                "group_id": f"coco_{coco_id}",
                "author_id": master_authors.get(key, author_id),
            }
        )

    if coco_download_tasks:
        print(f"[fs-coco] Downloading {len(coco_download_tasks)} missing MS-COCO reference photos...")
        ok_cnt = 0
        fail_cnt = 0
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(_download_coco_image, cid, path): (cid, path) for cid, path in coco_download_tasks}
            for i, fut in enumerate(as_completed(futs), start=1):
                if fut.result():
                    ok_cnt += 1
                else:
                    fail_cnt += 1
                if i % 1000 == 0 or i == len(coco_download_tasks):
                    print(f"  MS-COCO photos: {i}/{len(coco_download_tasks)} (ok={ok_cnt}, fail={fail_cnt})")

    # Keep only rows whose sketch + photo files actually exist on disk
    final_rows = []
    for row in prelim:
        if (out_root / row["sketch_path"]).exists() and (out_root / row["image_path"]).exists():
            final_rows.append(row)
        else:
            row_copy = dict(row)
            if not (out_root / row["image_path"]).exists():
                row_copy["image_path"] = None
            if (out_root / row["sketch_path"]).exists():
                final_rows.append(row_copy)

    ann_path = out_root / "annotations.jsonl"
    with ann_path.open("w", encoding="utf-8") as f:
        for row in final_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    with_img = sum(1 for r in final_rows if r.get("image_path"))
    with_str = sum(1 for r in final_rows if r.get("stroke_path"))
    return {
        "status": "completed",
        "source": "official_archive",
        "total_records": len(final_rows),
        "with_images": with_img,
        "with_strokes": with_str,
        "annotations_path": str(ann_path),
    }


def _materialize_fscoco_from_hf(out_root: Path) -> Dict[str, Any]:
    """Fallback to public un-gated HF FS-COCO Parquet dataset."""
    from datasets import load_dataset

    for repo_id in ["sambob/fscoco_sketch", "xiaoyue1028/fscoco_sketch"]:
        try:
            print(f"[fs-coco] Trying Hugging Face dataset {repo_id}...")
            ds_dict = load_dataset(repo_id)
            sk_out = out_root / "sketches"
            im_out = out_root / "images"
            sk_out.mkdir(parents=True, exist_ok=True)
            im_out.mkdir(parents=True, exist_ok=True)

            rows: List[Dict[str, Any]] = []
            dl_tasks: List[Tuple[str, Path]] = []
            sample_counter = 0

            for split_name, ds in ds_dict.items():
                cols = ds.column_names
                print(f"  split={split_name}, n={len(ds)}, cols={cols}")
                mapped_split = "eval" if split_name == "test" else ("dev" if split_name in {"val", "validation"} else "train")
                for idx, ex in enumerate(ds):
                    img = ex.get("image") or ex.get("sketch")
                    if img is None:
                        continue
                    raw_id = str(ex.get("id") or ex.get("image_id") or ex.get("file_name") or f"{split_name}_{idx:05d}")
                    sample_id = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(raw_id).stem) + f"_{sample_counter:05d}"
                    sample_counter += 1
                    sk_path = sk_out / f"{sample_id}.png"
                    if not sk_path.exists():
                        img.convert("RGB").save(sk_path)

                    cap = ex.get("text") or ex.get("caption") or ex.get("prompt") or "a freehand scene sketch"
                    captions = cap if isinstance(cap, list) else [str(cap)]

                    coco_digits = re.sub(r"\D", "", str(ex.get("image_id") or raw_id))
                    group_id = f"coco_{coco_digits or sample_id}"
                    im_rel = None
                    if coco_digits:
                        dst_im = im_out / f"{sample_id}.jpg"
                        dl_tasks.append((coco_digits, dst_im))
                        im_rel = f"images/{sample_id}.jpg"

                    rows.append(
                        {
                            "sample_id": sample_id,
                            "split": mapped_split,
                            "sketch_path": f"sketches/{sample_id}.png",
                            "image_path": im_rel,
                            "captions": captions,
                            "stroke_path": None,
                            "group_id": group_id,
                            "author_id": str(ex["user_id"]) if ex.get("user_id") is not None else None,
                        }
                    )

            if dl_tasks:
                print(f"[fs-coco] Downloading {len(dl_tasks)} MS-COCO photos for {repo_id}...")
                with ThreadPoolExecutor(max_workers=16) as pool:
                    futs = {pool.submit(_download_coco_image, cid, path): path for cid, path in dl_tasks}
                    ok = sum(1 for fut in as_completed(futs) if fut.result())
                    print(f"  Downloaded {ok}/{len(dl_tasks)} paired MS-COCO photos")

            for r in rows:
                if r["image_path"] and not (out_root / r["image_path"]).exists():
                    r["image_path"] = None

            ann_path = out_root / "annotations.jsonl"
            with ann_path.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, sort_keys=True) + "\n")

            return {
                "status": "completed",
                "source": repo_id,
                "total_records": len(rows),
                "with_images": sum(1 for r in rows if r["image_path"]),
                "with_strokes": 0,
                "annotations_path": str(ann_path),
            }
        except Exception as exc:
            print(f"[fs-coco] {repo_id} failed: {exc}")

    return {"status": "failed_all_sources"}


def download_fscoco(data_dir: Path) -> Dict[str, Any]:
    out_root = data_dir / "fs_coco"
    ann_path = out_root / "annotations.jsonl"
    if ann_path.exists() and ann_path.stat().st_size > 10000:
        n_lines = sum(1 for _ in ann_path.open("r", encoding="utf-8"))
        print(f"[fs-coco] Already materialized ({n_lines} rows) at {ann_path}")
        return {"status": "already_present", "total_records": n_lines, "annotations_path": str(ann_path)}

    dl_dir = data_dir / "_downloads"
    raw_dir = data_dir / "_raw_fscoco"
    archive = _fetch_fscoco_archive(dl_dir)
    if archive is not None:
        if not any(raw_dir.iterdir()) if raw_dir.exists() else True:
            print(f"[fs-coco] Extracting {archive} -> {raw_dir}...")
            _safe_extract_tar(archive, raw_dir)
        res = _materialize_fscoco_from_extracted(raw_dir, out_root)
        if res.get("status") == "completed":
            return res

    return _materialize_fscoco_from_hf(out_root)


def download_seva(data_dir: Path, allow_network: bool = True) -> Dict[str, Any]:
    out_root = data_dir / "seva"
    dl_dir = data_dir / "_downloads"
    raw_dir = out_root / "raw_repo"
    records_path = out_root / "seva_records.jsonl"
    ext_dl_dir = out_root / "raw_external"
    rec_zip = ext_dl_dir / "seva_recognition_data.zip"
    if records_path.exists() and records_path.stat().st_size > 1000 and (not allow_network or rec_zip.exists()):
        n_lines = sum(1 for _ in records_path.open("r", encoding="utf-8"))
        print(f"[seva] Already materialized ({n_lines} rows) at {records_path}")
        return {"status": "already_present", "total_records": n_lines}

    tar_path = dl_dir / "seva_repo.tar.gz"
    repo_url = "https://codeload.github.com/cogtoolslab/visual_abstractions_benchmarking_public2023/tar.gz/refs/heads/main"
    if allow_network and not _is_valid_archive(tar_path):
        print(f"[seva] Downloading {repo_url}...")
        _download_stream(repo_url, tar_path, timeout=60)

    if _is_valid_archive(tar_path) and not raw_dir.exists():
        _safe_extract_tar(tar_path, raw_dir)

    all_files = [p for p in raw_dir.rglob("*") if p.is_file()] if raw_dir.exists() else []
    print(f"[seva] Extracted {len(all_files)} repository files")

    # Search for external OSF / S3 / HF links in repo documentation and code
    external_urls: set[str] = set()
    osf_ids: set[str] = set()
    for p in all_files:
        if p.suffix.lower() in {".md", ".py", ".sh", ".r", ".txt", ".ipynb", ".json"} and p.stat().st_size < 2_000_000:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for m in re.findall(r"https?://[^\s)\"'>`]+", txt):
                m_clean = m.rstrip(".,;:)]}'\"")
                if any(k in m_clean.lower() for k in ["osf.io", "s3.", "amazonaws", "dropbox", "drive.google", "huggingface", "zenodo", "cogtoolslab"]):
                    external_urls.add(m_clean)
                osf_match = re.search(r"osf\.io/([a-z0-9]{5})", m_clean, flags=re.I)
                if osf_match:
                    osf_ids.add(osf_match.group(1).lower())

    # Attempt downloading any direct archives or OSF storage files linked by the official repo
    if allow_network:
        for url in sorted(external_urls):
            lower = url.lower()
            if any(lower.endswith(ext) for ext in [".zip", ".tar.gz", ".tgz", ".csv", ".json"]):
                fname = Path(url.split("?")[0]).name or "seva_ext.bin"
                dst = ext_dl_dir / fname
                if not dst.exists():
                    print(f"[seva] Trying direct external asset {url}...")
                    if _download_stream(url, dst, timeout=60):
                        if dst.suffix.lower() == ".zip" and zipfile.is_zipfile(dst):
                            with zipfile.ZipFile(dst, "r") as zf:
                                zf.extractall(ext_dl_dir / dst.stem)
                        elif tarfile.is_tarfile(dst):
                            _safe_extract_tar(dst, ext_dl_dir / dst.stem)

        for oid in sorted(osf_ids):
            try:
                api_url = f"https://api.osf.io/v2/nodes/{oid}/files/osfstorage/"
                print(f"[seva] Inspecting OSF node {oid}: {api_url}")
                r = requests.get(api_url, timeout=20, headers={"User-Agent": USER_AGENT})
                if r.status_code == 200:
                    items = r.json().get("data", [])
                    for item in items:
                        attrs = item.get("attributes", {})
                        links = item.get("links", {})
                        dl_link = links.get("download")
                        fname = attrs.get("name")
                        size = int(attrs.get("size") or 0)
                        print(f"  OSF entry: {fname} ({size / (1024**2):.2f} MiB) -> {dl_link}")
                        if dl_link and fname and size < 8 * 1024**3:
                            dst = ext_dl_dir / fname
                            if not dst.exists():
                                _download_stream(dl_link, dst, timeout=120)
                            if dst.exists() and dst.suffix.lower() == ".zip" and zipfile.is_zipfile(dst):
                                with zipfile.ZipFile(dst, "r") as zf:
                                    zf.extractall(ext_dl_dir / dst.stem)
                            elif dst.exists() and tarfile.is_tarfile(dst):
                                _safe_extract_tar(dst, ext_dl_dir / dst.stem)
            except Exception as exc:
                print(f"[seva] OSF node {oid} error: {exc}")

        # Also download Dropbox recognition experiment folder (&dl=1 -> zip) if linked
        ext_dl_dir.mkdir(parents=True, exist_ok=True)
        for url in sorted(external_urls):
            if "dropbox.com" in url.lower():
                dl_url = re.sub(r"([?&])dl=0\b", r"\1dl=1", url)
                if "dl=1" not in dl_url:
                    dl_url += ("&" if "?" in dl_url else "?") + "dl=1"
                if not (rec_zip.exists() and zipfile.is_zipfile(rec_zip)):
                    print(f"[seva] Downloading recognition experiment data from Dropbox: {dl_url}...")
                    if _download_stream(dl_url, rec_zip, timeout=60) and zipfile.is_zipfile(rec_zip):
                        with zipfile.ZipFile(rec_zip, "r") as zf:
                            zf.extractall(ext_dl_dir / "recognition_data")

    # Re-scan including raw_external, excluding __MACOSX and macOS resource forks
    scan_files = [
        p
        for p in out_root.rglob("*")
        if p.is_file()
        and "sketches/" not in str(p)
        and "__MACOSX" not in p.parts
        and not p.name.startswith("._")
    ]
    csvs = [p for p in scan_files if p.suffix.lower() == ".csv"]

    import pandas as pd

    records: List[Dict[str, Any]] = []
    human_csv = ext_dl_dir / "neurips_DB_human_clean.csv"
    png_base = ext_dl_dir / "seva_production_pngs" / "seva_production_pngs"

    if human_csv.exists() and png_base.exists():
        print(f"[seva] Indexing human sketches from {human_csv}...")
        existing_png_ids = {p.stem for p in png_base.glob("*.png") if not p.name.startswith("._")}
        usecols = ["_id", "concept", "abstraction", "num_strokes"]
        df = pd.read_csv(human_csv, usecols=usecols)
        for sid_raw, concept_raw, abs_raw in zip(df["_id"], df["concept"], df["abstraction"]):
            sid = str(sid_raw)
            if sid not in existing_png_ids:
                continue
            concept = str(concept_raw)
            records.append(
                {
                    "sample_id": sid,
                    "split": "eval",
                    "sketch_path": f"raw_external/seva_production_pngs/seva_production_pngs/{sid}.png",
                    "stroke_path": None,
                    "group_id": concept,
                    "target_concept": concept,
                    "human_response_dist": None,
                    "sparsity_level": int(abs_raw) if pd.notna(abs_raw) else None,
                }
            )
    else:
        pngs = [p for p in scan_files if p.suffix.lower() in {".png", ".jpg"}]
        for idx, p in enumerate(sorted(pngs)):
            if any(k in p.name.lower() for k in ["example", "logo", "demo"]) or "experiments" in p.parts:
                continue
            sid = f"seva_{idx:05d}_{re.sub(r'[^a-zA-Z0-9._-]', '_', p.stem)}"
            rel_sk = str(p.relative_to(out_root))
            concept = p.parent.name if p.parent.name not in {"sketches", "stimuli", "data"} else p.stem.split("_")[0]
            records.append(
                {
                    "sample_id": sid,
                    "split": "eval",
                    "sketch_path": rel_sk,
                    "stroke_path": None,
                    "group_id": concept,
                    "target_concept": concept,
                    "human_response_dist": None,
                    "sparsity_level": None,
                }
            )

    out_root.mkdir(parents=True, exist_ok=True)
    if records:
        with records_path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, sort_keys=True) + "\n")

    return {
        "status": "completed" if records else "metadata_only_repo_fetched",
        "repo_files": len(all_files),
        "csv_files": [str(c.relative_to(out_root)) for c in csvs],
        "external_urls": sorted(external_urls),
        "total_records": len(records),
    }


def download_models() -> Dict[str, Any]:
    results: Dict[str, str] = {}

    print("[models] Downloading openai/clip-vit-base-patch32...")
    try:
        from transformers import CLIPModel, CLIPProcessor

        CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        results["openai/clip-vit-base-patch32"] = "cached"
    except Exception as exc:
        results["openai/clip-vit-base-patch32"] = f"error: {exc}"

    print("[models] Downloading LPIPS AlexNet weights...")
    try:
        import lpips

        lpips.LPIPS(net="alex")
        results["lpips_alex"] = "cached"
    except Exception as exc:
        results["lpips_alex"] = f"error: {exc}"

    print("[models] Downloading lllyasviel/control_v11p_sd15_scribble & stable-diffusion-v1-5/stable-diffusion-v1-5...")
    try:
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

        cn = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_scribble",
            revision="main",
            torch_dtype=torch.float16,
        )
        StableDiffusionControlNetPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            controlnet=cn,
            revision="main",
            torch_dtype=torch.float16,
            safety_checker=None,
        )
        results["controlnet_sd15_scribble"] = "cached"
    except Exception as exc:
        results["controlnet_sd15_scribble"] = f"error: {exc}"

    return results


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    has_network = True
    try:
        socket.getaddrinfo("huggingface.co", 443)
    except OSError:
        has_network = False

    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    fscoco_res = download_fscoco(data_dir) if (has_network or (data_dir / "fs_coco" / "annotations.jsonl").exists()) else {"status": "offline_pending"}
    print("[summary] FS-COCO:", json.dumps(fscoco_res, indent=2))

    seva_res = download_seva(data_dir, allow_network=has_network)
    print("[summary] SEVA:", json.dumps(seva_res, indent=2))

    if not has_network:
        print("[network] Offline environment detected; run outside sandbox to fetch model checkpoints.", file=sys.stderr)
        return 1

    models_res = download_models()
    print("[summary] Models:", json.dumps(models_res, indent=2))

    report = {
        "fs_coco": fscoco_res,
        "seva": seva_res,
        "models": models_res,
    }
    report_path = data_dir / "download_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")
    return 0 if all(v == "cached" for v in models_res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
