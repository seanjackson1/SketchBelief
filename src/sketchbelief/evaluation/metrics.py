"""Evaluation metrics: structural edge fidelity, DINOv2 perceptual/diversity, CLIP, FID/KID, calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from sketchbelief.beliefs.spatial import exact_euclidean_distance_transform


@dataclass(frozen=True)
class MetricValue:
    """Structured metric output distinguishing valid values from N/A or missing checkpoints."""

    value: Optional[float]
    status: str = "ok"
    reason: Optional[str] = None


def _pil_to_gray_tensor(img: Image.Image, resolution: int) -> torch.Tensor:
    gray = ImageOps.grayscale(img).resize((resolution, resolution), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]


def extract_sobel_edge_mask(
    img: Image.Image,
    resolution: int = 512,
    edge_threshold: float = 0.18,
) -> np.ndarray:
    """Extract normalized 2D Sobel gradient magnitude binary edge mask at fixed resolution."""
    x = _pil_to_gray_tensor(img, resolution=resolution)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-12)
    max_mag = float(mag.max().item())
    if max_mag > 1e-6:
        mag = mag / max_mag
    mask = (mag[0, 0] >= edge_threshold).numpy().astype(bool)
    return mask


def _dilate_binary_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    k = 2 * radius + 1
    dilated = F.max_pool2d(t, kernel_size=k, stride=1, padding=radius)
    return (dilated[0, 0] > 0.5).numpy()


def compute_structural_edge_metrics(
    sketch_img: Image.Image,
    generated_img: Image.Image,
    resolution: int = 512,
    tolerance_radius: int = 2,
    edge_threshold: float = 0.18,
) -> Dict[str, MetricValue]:
    """Compute tolerance-aware Edge F1 (higher better) and symmetric Chamfer L1 (lower better)."""
    e_sk = extract_sobel_edge_mask(sketch_img, resolution=resolution, edge_threshold=edge_threshold)
    e_gen = extract_sobel_edge_mask(generated_img, resolution=resolution, edge_threshold=edge_threshold)

    n_sk = int(e_sk.sum())
    n_gen = int(e_gen.sum())
    diag = float(math.hypot(resolution, resolution))

    if n_sk == 0 and n_gen == 0:
        return {
            "structural_edge_f1": MetricValue(value=1.0),
            "structural_edge_recall_tol": MetricValue(value=1.0),
            "structural_chamfer_l1": MetricValue(value=0.0),
        }
    if n_sk == 0 or n_gen == 0:
        return {
            "structural_edge_f1": MetricValue(value=0.0),
            "structural_edge_recall_tol": MetricValue(value=0.0),
            "structural_chamfer_l1": MetricValue(value=diag),
        }

    dil_sk = _dilate_binary_mask(e_sk, tolerance_radius)
    dil_gen = _dilate_binary_mask(e_gen, tolerance_radius)
    precision = float((e_gen & dil_sk).sum()) / float(n_gen)
    recall = float((e_sk & dil_gen).sum()) / float(n_sk)
    if precision + recall > 0.0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    dt_sk = exact_euclidean_distance_transform(e_sk)
    dt_gen = exact_euclidean_distance_transform(e_gen)
    d_gen_to_sk = float(dt_sk[e_gen].mean())
    d_sk_to_gen = float(dt_gen[e_sk].mean())
    chamfer = 0.5 * (d_gen_to_sk + d_sk_to_gen)

    return {
        "structural_edge_f1": MetricValue(value=float(f1)),
        "structural_edge_recall_tol": MetricValue(value=float(recall)),
        "structural_chamfer_l1": MetricValue(value=float(chamfer)),
    }


class DINOv2FeatureExtractor:
    """Offline feature extractor backed by locally cached facebook/dinov2-large."""

    def __init__(
        self,
        model_id: str = "facebook/dinov2-large",
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.device = device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.local_files_only = local_files_only
        self._processor: Optional[Any] = None
        self._model: Optional[Any] = None
        self._load_error: Optional[str] = None
        self._checked = False

    def is_available(self) -> bool:
        if not self._checked:
            self._checked = True
            try:
                from transformers import AutoImageProcessor, AutoModel

                self._processor = AutoImageProcessor.from_pretrained(
                    self.model_id, local_files_only=self.local_files_only
                )
                self._model = (
                    AutoModel.from_pretrained(self.model_id, local_files_only=self.local_files_only)
                    .to(self.device)
                    .eval()
                )
            except Exception as exc:  # noqa: BLE001
                self._load_error = str(exc)
        return self._model is not None and self._processor is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @torch.inference_mode()
    def extract(
        self,
        images: Sequence[Image.Image],
        batch_size: int = 16,
        normalize: bool = True,
    ) -> np.ndarray:
        """Extract [N, D] DINOv2 CLS embeddings (L2-normalized if normalize=True, raw for FD_DINOv2)."""
        if not self.is_available():
            raise RuntimeError(f"DINOv2 model unavailable: {self._load_error}")
        assert self._processor is not None and self._model is not None
        feats: List[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[start : start + batch_size]]
            inputs = self._processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self._model(**inputs)
            cls_emb = out.last_hidden_state[:, 0]
            if normalize:
                cls_emb = F.normalize(cls_emb, p=2, dim=-1)
            feats.append(cls_emb.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(feats, axis=0) if feats else np.zeros((0, 1024), dtype=np.float64)


class InceptionV3FeatureExtractor:
    """Standard unnormalized 2048-d Inception-v3 pool3 extractor for standard FID and KID."""

    _WEIGHT_FILENAME = "inception_v3_google-0cc3c7bd.pth"

    def __init__(
        self,
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.device = device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.local_files_only = local_files_only
        self._model: Optional[Any] = None
        self._load_error: Optional[str] = None
        self._checked = False

    def is_available(self) -> bool:
        if not self._checked:
            self._checked = True
            try:
                import torch.nn as nn
                from torchvision.models import Inception_V3_Weights, inception_v3

                if self.local_files_only:
                    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / self._WEIGHT_FILENAME
                    if not ckpt.exists():
                        self._load_error = f"TorchHub Inception-v3 weights not found at {ckpt}"
                        return False
                model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
                model.fc = nn.Identity()
                self._model = model.to(self.device).eval()
            except Exception as exc:  # noqa: BLE001
                self._load_error = str(exc)
        return self._model is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @torch.inference_mode()
    def extract(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Extract unnormalized [N, 2048] Inception-v3 pool3 features from PIL RGB images."""
        if not self.is_available():
            raise RuntimeError(f"Inception-v3 model unavailable: {self._load_error}")
        assert self._model is not None
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        feats: List[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch_pil = [
                im.convert("RGB").resize((299, 299), resample=Image.Resampling.BICUBIC)
                for im in images[start : start + batch_size]
            ]
            arr = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in batch_pil], axis=0)
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device)
            x = (x - mean) / std
            out = self._model(x)
            if hasattr(out, "logits"):
                out = out.logits
            feats.append(out.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(feats, axis=0) if feats else np.zeros((0, 2048), dtype=np.float64)


class CLIPAlignmentScorer:
    """CLIP image-text cosine similarity scorer (marks unavailable cleanly if weights absent)."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.device = device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.local_files_only = local_files_only
        self._processor: Optional[Any] = None
        self._model: Optional[Any] = None
        self._load_error: Optional[str] = None
        self._checked = False

    def is_available(self) -> bool:
        if not self._checked:
            self._checked = True
            try:
                if self.local_files_only:
                    from huggingface_hub import try_to_load_from_cache

                    cached = try_to_load_from_cache(self.model_id, "config.json")
                    if cached is None:
                        self._load_error = f"Model '{self.model_id}' not found in local Hugging Face cache"
                        return False

                from transformers import CLIPModel, CLIPProcessor

                self._processor = CLIPProcessor.from_pretrained(
                    self.model_id, local_files_only=self.local_files_only
                )
                self._model = (
                    CLIPModel.from_pretrained(self.model_id, local_files_only=self.local_files_only)
                    .to(self.device)
                    .eval()
                )
            except Exception as exc:  # noqa: BLE001
                self._load_error = str(exc)
        return self._model is not None and self._processor is not None

    @torch.inference_mode()
    def score(self, image: Image.Image, caption: Optional[str]) -> MetricValue:
        if not caption or not caption.strip():
            return MetricValue(value=None, status="not_applicable", reason="Missing reference caption")
        if not self.is_available():
            return MetricValue(
                value=None,
                status="unavailable_missing_checkpoint",
                reason=f"CLIP checkpoint '{self.model_id}' unavailable locally: {self._load_error}",
            )
        assert self._processor is not None and self._model is not None
        inputs = self._processor(
            text=[caption],
            images=[image.convert("RGB")],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self._model(**inputs)
        img_emb = F.normalize(outputs.image_embeds, p=2, dim=-1)
        txt_emb = F.normalize(outputs.text_embeds, p=2, dim=-1)
        cos_sim = float((img_emb * txt_emb).sum().item())
        return MetricValue(value=cos_sim, status="ok")

    @torch.inference_mode()
    def score_photorealism(self, image: Image.Image) -> MetricValue:
        """CLIP style margin: cos(img, 'a real photograph') - cos(img, 'a 3d render, cgi, painting, illustration')."""
        if not self.is_available():
            return MetricValue(
                value=None,
                status="unavailable_missing_checkpoint",
                reason=f"CLIP checkpoint '{self.model_id}' unavailable locally: {self._load_error}",
            )
        assert self._processor is not None and self._model is not None
        prompts = ["a real photograph", "a 3d render, cgi, painting, illustration"]
        inputs = self._processor(
            text=prompts,
            images=[image.convert("RGB")],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self._model(**inputs)
        img_emb = F.normalize(outputs.image_embeds, p=2, dim=-1)
        txt_emb = F.normalize(outputs.text_embeds, p=2, dim=-1)
        sims = (img_emb @ txt_emb.T).squeeze(0)
        return MetricValue(value=float((sims[0] - sims[1]).item()), status="ok")

    @torch.inference_mode()
    def score_image_pair(self, image_a: Image.Image, image_b: Image.Image) -> MetricValue:
        """CLIP image-image cosine similarity (e.g. black-on-white sketch vs generated photo)."""
        if not self.is_available():
            return MetricValue(
                value=None,
                status="unavailable_missing_checkpoint",
                reason=f"CLIP checkpoint '{self.model_id}' unavailable locally: {self._load_error}",
            )
        assert self._processor is not None and self._model is not None
        inputs = self._processor(
            images=[image_a.convert("RGB"), image_b.convert("RGB")],
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        emb = self._model.get_image_features(**inputs)
        if not isinstance(emb, torch.Tensor):
            emb = emb.pooler_output
        emb = F.normalize(emb.float(), p=2, dim=-1)
        cos_sim = float((emb[0] * emb[1]).sum().item())
        return MetricValue(value=float(np.clip(cos_sim, -1.0, 1.0)), status="ok")

    @torch.inference_mode()
    def score_many(
        self,
        images: Sequence[Image.Image],
        captions: Sequence[Optional[str]],
        sketches: Sequence[Image.Image],
        batch_size: int = 32,
    ) -> tuple[list[MetricValue], list[MetricValue], list[MetricValue]]:
        """Batched CLIP-T, sketch-image cosine, and photorealism. Same model as the single-image scorers."""
        n = len(images)
        text_out = [MetricValue(value=None, status="not_applicable", reason="Missing reference caption") for _ in range(n)]
        pair_out = [MetricValue(value=None, status="unavailable_missing_checkpoint", reason="CLIP unavailable") for _ in range(n)]
        photo_out = [MetricValue(value=None, status="unavailable_missing_checkpoint", reason="CLIP unavailable") for _ in range(n)]
        if not self.is_available():
            reason = f"CLIP checkpoint '{self.model_id}' unavailable locally: {self._load_error}"
            missing = MetricValue(value=None, status="unavailable_missing_checkpoint", reason=reason)
            return [missing for _ in range(n)], [missing for _ in range(n)], [missing for _ in range(n)]
        assert self._processor is not None and self._model is not None
        photo_prompts = ["a real photograph", "a 3d render, cgi, painting, illustration"]
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            imgs = [im.convert("RGB") for im in images[start:end]]
            sks = [im.convert("RGB") for im in sketches[start:end]]
            caps = [(" " if not (c and str(c).strip()) else str(c)) for c in captions[start:end]]
            inputs = self._processor(
                text=caps,
                images=imgs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self._model(**inputs)
            img_emb = F.normalize(outputs.image_embeds.float(), p=2, dim=-1)
            txt_emb = F.normalize(outputs.text_embeds.float(), p=2, dim=-1)
            cos = (img_emb * txt_emb).sum(dim=-1)
            pair_inputs = self._processor(images=sks + imgs, return_tensors="pt")
            pair_inputs = {k: v.to(self.device) for k, v in pair_inputs.items()}
            pair_emb = self._model.get_image_features(**pair_inputs)
            if not isinstance(pair_emb, torch.Tensor):
                pair_emb = pair_emb.pooler_output
            pair_emb = F.normalize(pair_emb.float(), p=2, dim=-1)
            b = end - start
            pair_cos = (pair_emb[:b] * pair_emb[b:]).sum(dim=-1)
            photo_inputs = self._processor(
                text=photo_prompts,
                images=imgs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            photo_inputs = {k: v.to(self.device) for k, v in photo_inputs.items()}
            photo_out_m = self._model(**photo_inputs)
            photo_img = F.normalize(photo_out_m.image_embeds.float(), p=2, dim=-1)
            photo_txt = F.normalize(photo_out_m.text_embeds.float(), p=2, dim=-1)
            photo_sims = photo_img @ photo_txt.T
            for i in range(b):
                cap = captions[start + i]
                if cap and str(cap).strip():
                    text_out[start + i] = MetricValue(value=float(cos[i].item()), status="ok")
                pair_out[start + i] = MetricValue(
                    value=float(np.clip(pair_cos[i].item(), -1.0, 1.0)), status="ok"
                )
                photo_out[start + i] = MetricValue(
                    value=float((photo_sims[i, 0] - photo_sims[i, 1]).item()), status="ok"
                )
        return text_out, pair_out, photo_out


class LPIPSScorer:
    """LPIPS perceptual distance scorer (AlexNet backbone) using cached TorchHub weights."""

    def __init__(
        self,
        net: str = "alex",
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.net = net
        self.device = device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.local_files_only = local_files_only
        self._fn: Optional[Any] = None
        self._load_error: Optional[str] = None
        self._checked = False

    def is_available(self) -> bool:
        if not self._checked:
            self._checked = True
            try:
                import lpips

                if self.local_files_only and self.net == "alex":
                    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth"
                    if not ckpt.exists():
                        self._load_error = f"TorchHub AlexNet weights not found at {ckpt}"
                        return False
                self._fn = lpips.LPIPS(net=self.net, verbose=False).to(self.device).eval()
            except Exception as exc:  # noqa: BLE001
                self._load_error = str(exc)
        return self._fn is not None

    @staticmethod
    def _to_lpips_tensor(img: Image.Image, size: tuple[int, int], device: str) -> torch.Tensor:
        resized = img.convert("RGB").resize(size, resample=Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    @torch.inference_mode()
    def score(
        self,
        gen_img: Image.Image,
        ref_img: Optional[Image.Image],
        eval_size: Optional[tuple[int, int]] = None,
    ) -> MetricValue:
        if ref_img is None:
            return MetricValue(value=None, status="not_applicable", reason="Reference image missing")
        if not self.is_available():
            return MetricValue(
                value=None,
                status="unavailable_missing_checkpoint",
                reason=f"LPIPS '{self.net}' unavailable locally: {self._load_error}",
            )
        assert self._fn is not None
        size = eval_size if eval_size is not None else gen_img.size
        t_gen = self._to_lpips_tensor(gen_img, size, self.device)
        t_ref = self._to_lpips_tensor(ref_img, size, self.device)
        val = float(self._fn(t_gen, t_ref).item())
        return MetricValue(value=val, status="ok")

    @torch.inference_mode()
    def score_many(
        self,
        gen_imgs: Sequence[Image.Image],
        ref_imgs: Sequence[Optional[Image.Image]],
        eval_size: tuple[int, int],
        batch_size: int = 16,
    ) -> list[MetricValue]:
        n = len(gen_imgs)
        out = [MetricValue(value=None, status="not_applicable", reason="Reference image missing") for _ in range(n)]
        if not self.is_available():
            reason = f"LPIPS '{self.net}' unavailable locally: {self._load_error}"
            return [MetricValue(value=None, status="unavailable_missing_checkpoint", reason=reason) for _ in range(n)]
        assert self._fn is not None
        valid = [i for i, ref in enumerate(ref_imgs) if ref is not None]
        for start in range(0, len(valid), batch_size):
            idxs = valid[start : start + batch_size]
            gens = torch.cat([self._to_lpips_tensor(gen_imgs[i], eval_size, self.device) for i in idxs], dim=0)
            refs = torch.cat([self._to_lpips_tensor(ref_imgs[i], eval_size, self.device) for i in idxs], dim=0)  # type: ignore[arg-type]
            vals = self._fn(gens, refs).view(-1)
            for i, val in zip(idxs, vals):
                out[i] = MetricValue(value=float(val.item()), status="ok")
        return out


def compute_brier_score(
    probs: Sequence[float] | np.ndarray,
    target: int | Sequence[float] | np.ndarray,
) -> MetricValue:
    """Compute multi-class Brier score sum_k (p_k - y_k)^2 against hard index or soft distribution."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"Expected 1D non-empty probability vector, got shape {p.shape}")
    if np.ndim(target) == 0:
        idx = int(target)
        if not (0 <= idx < p.size):
            raise ValueError(f"Target class index {idx} out of bounds for K={p.size}")
        y = np.zeros_like(p)
        y[idx] = 1.0
    else:
        y = np.asarray(target, dtype=np.float64)
        if y.shape != p.shape:
            raise ValueError(f"Target shape {y.shape} does not match probs shape {p.shape}")
    return MetricValue(value=float(np.sum((p - y) ** 2)), status="ok")


def compute_categorical_nll(
    probs: Sequence[float] | np.ndarray,
    target: int | Sequence[float] | np.ndarray,
    eps: float = 1e-12,
) -> MetricValue:
    """Compute categorical negative log-likelihood -sum_k y_k log(p_k) (proper scoring rule)."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"Expected 1D non-empty probability vector, got shape {p.shape}")
    p = np.clip(p, eps, 1.0)
    if np.ndim(target) == 0:
        idx = int(target)
        if not (0 <= idx < p.size):
            raise ValueError(f"Target class index {idx} out of bounds for K={p.size}")
        return MetricValue(value=float(-math.log(float(p[idx]))), status="ok")
    y = np.asarray(target, dtype=np.float64)
    if y.shape != p.shape:
        raise ValueError(f"Target shape {y.shape} does not match probs shape {p.shape}")
    return MetricValue(value=float(-np.sum(y * np.log(p))), status="ok")


def compute_multilabel_brier(
    probs: Sequence[float] | np.ndarray,
    targets: Sequence[float] | np.ndarray,
) -> MetricValue:
    """Compute mean binary Brier score mean_j (p_j - y_j)^2 for independent multi-label sigmoids."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if p.shape != y.shape or p.size == 0:
        raise ValueError(f"Mismatched or empty shapes for multi-label Brier: p={p.shape}, y={y.shape}")
    return MetricValue(value=float(np.mean((p - y) ** 2)), status="ok")


def compute_ece(
    confidences: Sequence[float] | np.ndarray,
    accuracies: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> MetricValue:
    """Compute equal-width Expected Calibration Error (ECE) over [0, 1]."""
    conf = np.asarray(confidences, dtype=np.float64)
    acc = np.asarray(accuracies, dtype=np.float64)
    if conf.shape != acc.shape or conf.ndim != 1:
        raise ValueError(f"Mismatched shapes for ECE: conf={conf.shape}, acc={acc.shape}")
    n = conf.size
    if n == 0:
        return MetricValue(value=None, status="not_applicable", reason="Empty sample array for ECE")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return MetricValue(value=float(ece), status="ok")


def compute_within_sketch_diversity(embeddings: np.ndarray) -> MetricValue:
    """Compute mean pairwise cosine distance 1 - cos(f_i, f_j) across M >= 2 seeds."""
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] < 2:
        return MetricValue(
            value=None,
            status="not_applicable",
            reason="Requires >= 2 seeds per sketch for within-sketch diversity",
        )
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / np.maximum(norms, 1e-12)
    sim = emb_norm @ emb_norm.T
    m = emb.shape[0]
    iu = np.triu_indices(m, k=1)
    dists = 1.0 - sim[iu]
    return MetricValue(value=float(np.mean(dists)), status="ok")


def _matrix_sqrt_trace_product(cov_a: np.ndarray, cov_b: np.ndarray) -> float:
    """Compute Tr((cov_a @ cov_b)^{1/2}) via symmetric PSD eigendecomposition."""
    vals_a, vecs_a = np.linalg.eigh(0.5 * (cov_a + cov_a.T))
    vals_a = np.maximum(vals_a, 0.0)
    sqrt_a = (vecs_a * np.sqrt(vals_a)) @ vecs_a.T
    prod = sqrt_a @ (0.5 * (cov_b + cov_b.T)) @ sqrt_a
    vals_p = np.linalg.eigvalsh(0.5 * (prod + prod.T))
    return float(np.sum(np.sqrt(np.maximum(vals_p, 0.0))))


def compute_fid(
    real_features: np.ndarray,
    gen_features: np.ndarray,
    min_samples: int = 50,
) -> MetricValue:
    """Compute Frechet distance with strict small-cohort sample-size guard."""
    r = np.asarray(real_features, dtype=np.float64)
    g = np.asarray(gen_features, dtype=np.float64)
    if r.ndim != 2 or g.ndim != 2 or r.shape[1] != g.shape[1]:
        raise ValueError(f"Invalid feature shapes for FID: real={r.shape}, gen={g.shape}")
    if r.shape[0] < min_samples or g.shape[0] < min_samples:
        return MetricValue(
            value=None,
            status="not_applicable_small_n",
            reason=f"FID requires N >= {min_samples} samples per split (got real={r.shape[0]}, gen={g.shape[0]})",
        )
    mu_r = np.mean(r, axis=0)
    mu_g = np.mean(g, axis=0)
    cov_r = np.cov(r, rowvar=False)
    cov_g = np.cov(g, rowvar=False)
    diff = mu_r - mu_g
    tr_sqrt = _matrix_sqrt_trace_product(cov_r, cov_g)
    fid_val = float(np.dot(diff, diff) + np.trace(cov_r) + np.trace(cov_g) - 2.0 * tr_sqrt)
    return MetricValue(value=max(0.0, fid_val), status="ok")


def compute_kid(
    real_features: np.ndarray,
    gen_features: np.ndarray,
    min_samples: int = 20,
    degree: int = 3,
    n_subsets: int = 50,
    subset_size: Optional[int] = None,
    seed: int = 42,
) -> MetricValue:
    """Compute unbiased Kernel Inception Distance (polynomial MMD^2) with N guard."""
    r = np.asarray(real_features, dtype=np.float64)
    g = np.asarray(gen_features, dtype=np.float64)
    if r.ndim != 2 or g.ndim != 2 or r.shape[1] != g.shape[1]:
        raise ValueError(f"Invalid feature shapes for KID: real={r.shape}, gen={g.shape}")
    if r.shape[0] < min_samples or g.shape[0] < min_samples:
        return MetricValue(
            value=None,
            status="not_applicable_small_n",
            reason=f"KID requires N >= {min_samples} samples per split (got real={r.shape[0]}, gen={g.shape[0]})",
        )
    m = subset_size or min(r.shape[0], g.shape[0], 100)
    d = float(r.shape[1])
    rng = np.random.Generator(np.random.PCG64(seed))
    mmds: List[float] = []
    for _ in range(n_subsets):
        ir = rng.choice(r.shape[0], size=m, replace=False)
        ig = rng.choice(g.shape[0], size=m, replace=False)
        xr = r[ir]
        xg = g[ig]
        k_rr = ((xr @ xr.T) / d + 1.0) ** degree
        k_gg = ((xg @ xg.T) / d + 1.0) ** degree
        k_rg = ((xr @ xg.T) / d + 1.0) ** degree
        np.fill_diagonal(k_rr, 0.0)
        np.fill_diagonal(k_gg, 0.0)
        term_rr = k_rr.sum() / (m * (m - 1))
        term_gg = k_gg.sum() / (m * (m - 1))
        term_rg = 2.0 * k_rg.sum() / (m * m)
        mmds.append(float(term_rr + term_gg - term_rg))
    return MetricValue(value=float(np.mean(mmds)), status="ok")


def compute_jensen_shannon_divergence(
    p_probs: Sequence[float] | np.ndarray,
    q_probs: Sequence[float] | np.ndarray,
    normalize_log2: bool = True,
) -> MetricValue:
    """Compute symmetric Jensen-Shannon divergence between two distributions P and Q."""
    p = np.asarray(p_probs, dtype=np.float64)
    q = np.asarray(q_probs, dtype=np.float64)
    if p.ndim != 1 or q.ndim != 1 or p.shape != q.shape or p.size == 0:
        raise ValueError(f"Expected matching non-empty 1D distributions, got P={p.shape}, Q={q.shape}")
    if np.any(p < 0.0) or np.any(q < 0.0):
        raise ValueError("Probabilities must be nonnegative")
    sp = float(p.sum())
    sq = float(q.sum())
    if sp <= 0.0 or sq <= 0.0:
        raise ValueError("Distributions must have positive total probability mass")
    p = p / sp
    q = q / sq
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    jsd = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    if normalize_log2:
        jsd = jsd / math.log(2.0)
    return MetricValue(value=float(np.clip(jsd, 0.0, 1.0 if normalize_log2 else math.log(2.0))), status="ok")


def compute_sketch_image_retrieval_similarity(
    sketch_emb: np.ndarray,
    gen_emb: np.ndarray,
) -> MetricValue:
    """Compute cosine similarity between normalized sketch and generated image embeddings."""
    s = np.asarray(sketch_emb, dtype=np.float64).ravel()
    g = np.asarray(gen_emb, dtype=np.float64).ravel()
    if s.shape != g.shape or s.size == 0:
        raise ValueError(f"Embedding shape mismatch: sketch={s.shape}, gen={g.shape}")
    ns = float(np.linalg.norm(s))
    ng = float(np.linalg.norm(g))
    if ns <= 1e-12 or ng <= 1e-12:
        return MetricValue(value=None, status="not_applicable", reason="Zero-norm embedding encountered")
    cos_sim = float(np.dot(s / ns, g / ng))
    return MetricValue(value=float(np.clip(cos_sim, -1.0, 1.0)), status="ok")
