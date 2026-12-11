"""Categorical semantic belief representations, entropy, and deterministic prompt sampling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class CategoricalBelief:
    """Validated categorical concept distribution p(c | s) over K concepts."""

    concepts: Tuple[str, ...]
    probs: np.ndarray
    provenance: str = "unspecified"

    def __post_init__(self) -> None:
        if len(self.concepts) == 0:
            raise ValueError("CategoricalBelief requires at least K=1 concept")
        arr = np.asarray(self.probs, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != len(self.concepts):
            raise ValueError(
                f"Shape mismatch: got {len(self.concepts)} concepts and probs shape {arr.shape}"
            )
        if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
            raise ValueError("Probabilities must be finite (no NaN or Inf)")
        if np.any(arr < -1e-12):
            raise ValueError(f"Probabilities must be nonnegative, got min={arr.min()}")
        arr = np.clip(arr, 0.0, None)
        total = float(arr.sum())
        if total <= 0.0:
            raise ValueError("Sum of probabilities must be strictly positive")
        if abs(total - 1.0) > 1e-5:
            raise ValueError(f"Probabilities must sum to 1.0 (got {total:.8f}); pass normalize=True to from_probs")
        # Normalize minor floating-point drift while preserving exact array immutability
        normalized = arr / total
        normalized.setflags(write=False)
        object.__setattr__(self, "concepts", tuple(self.concepts))
        object.__setattr__(self, "probs", normalized)

    @property
    def num_classes(self) -> int:
        return len(self.concepts)

    @classmethod
    def from_probs(
        cls,
        concept_probs: Mapping[str, float],
        normalize: bool = False,
        provenance: str = "from_probs",
    ) -> "CategoricalBelief":
        """Construct a CategoricalBelief from a mapping of concept -> probability."""
        if not concept_probs:
            raise ValueError("concept_probs mapping cannot be empty")
        concepts = tuple(concept_probs.keys())
        arr = np.asarray([float(concept_probs[c]) for c in concepts], dtype=np.float64)
        if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
            raise ValueError("concept_probs contains NaN or Inf")
        if np.any(arr < 0.0):
            raise ValueError(f"Negative probability in concept_probs: min={arr.min()}")
        total = float(arr.sum())
        if total <= 0.0:
            raise ValueError("Sum of concept_probs must be > 0")
        if normalize:
            arr = arr / total
        return cls(concepts=concepts, probs=arr, provenance=provenance)

    @classmethod
    def from_logits(
        cls,
        concepts: Sequence[str],
        logits: Sequence[float],
        temperature: float = 1.0,
        provenance: str = "from_logits",
    ) -> "CategoricalBelief":
        """Construct a calibrated CategoricalBelief via temperature-scaled softmax."""
        if temperature <= 0.0:
            raise ValueError(f"Temperature must be > 0, got {temperature}")
        arr = np.asarray(logits, dtype=np.float64) / float(temperature)
        arr = arr - np.max(arr)
        exp_arr = np.exp(arr)
        probs = exp_arr / float(exp_arr.sum())
        return cls(concepts=tuple(concepts), probs=probs, provenance=provenance)

    @classmethod
    def uniform(cls, concepts: Sequence[str], provenance: str = "uniform_fallback") -> "CategoricalBelief":
        """Return a maximum-entropy uniform distribution (used e.g. for missing observations)."""
        k = len(concepts)
        if k == 0:
            raise ValueError("Cannot build uniform belief over 0 concepts")
        return cls(concepts=tuple(concepts), probs=np.full(k, 1.0 / k, dtype=np.float64), provenance=provenance)

    @classmethod
    def with_ood_mass(
        cls,
        concept_probs: Mapping[str, float],
        ood_label: str = "<unk>",
        ood_threshold: float = 0.05,
        provenance: str = "ood_augmented",
    ) -> "CategoricalBelief":
        """Attach explicit OOD mass when max confidence is low or total mass < 1."""
        base = cls.from_probs(concept_probs, normalize=True, provenance=provenance)
        max_p = float(base.probs.max())
        if max_p < ood_threshold and ood_label not in base.concepts:
            merged: Dict[str, float] = {c: 0.5 * float(p) for c, p in zip(base.concepts, base.probs)}
            merged[ood_label] = 0.5
            return cls.from_probs(merged, normalize=True, provenance=provenance)
        return base

    def entropy(self) -> float:
        """Compute Shannon entropy H(p) = -sum_{p_k > 0} p_k log p_k (nats)."""
        pos = self.probs[self.probs > 0.0]
        if pos.size == 0 or self.num_classes == 1:
            return 0.0
        return float(-np.sum(pos * np.log(pos)))

    def normalized_entropy(self) -> float:
        """Compute entropy normalized by log(K) in [0, 1] (returns 0.0 when K == 1)."""
        if self.num_classes <= 1:
            return 0.0
        h = self.entropy()
        return float(np.clip(h / math.log(self.num_classes), 0.0, 1.0))

    def temperature_scale(self, temperature: float) -> "CategoricalBelief":
        """Apply post-hoc temperature scaling to positive probabilities."""
        if temperature <= 0.0:
            raise ValueError(f"Temperature must be > 0, got {temperature}")
        mask = self.probs > 0.0
        scaled = np.zeros_like(self.probs)
        log_p = np.log(self.probs[mask]) / float(temperature)
        log_p -= np.max(log_p)
        exp_p = np.exp(log_p)
        scaled[mask] = exp_p / float(exp_p.sum())
        return CategoricalBelief(
            concepts=self.concepts,
            probs=scaled,
            provenance=f"{self.provenance}:T={temperature}",
        )

    def sample_concept(self, seed: int) -> Tuple[str, float]:
        """Deterministically sample a single concept c* ~ p(c | s) using PCG64 RNG."""
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        idx = int(rng.choice(self.num_classes, p=self.probs))
        return self.concepts[idx], float(self.probs[idx])

    def map_concept(self) -> Tuple[str, float]:
        """Return the highest-probability concept (MAP estimate)."""
        idx = int(np.argmax(self.probs))
        return self.concepts[idx], float(self.probs[idx])

    def shuffle_weights(self, seed: int) -> "CategoricalBelief":
        """Permute belief weights across concepts (proposal ablation: preserves H(p), breaks alignment)."""
        rng = np.random.Generator(np.random.PCG64(int(seed)))
        shuffled = rng.permutation(self.probs)
        return CategoricalBelief(
            concepts=self.concepts,
            probs=shuffled,
            provenance=f"{self.provenance}:shuffled_s{seed}",
        )

    @staticmethod
    def concept_to_prompt(
        concept: str,
        template: str = "a photorealistic scene featuring {concept}",
        ood_prompt: str = "a photorealistic natural scene",
    ) -> str:
        """Convert a sampled concept name into a conditioning text prompt."""
        clean = str(concept).strip().replace("_", " ")
        if not clean or clean in {"<unk>", "ood", "unknown"}:
            return ood_prompt
        return template.format(concept=clean)

    def to_dict(self) -> Dict[str, object]:
        return {
            "concepts": list(self.concepts),
            "probs": [float(p) for p in self.probs],
            "entropy_nats": self.entropy(),
            "normalized_entropy": self.normalized_entropy(),
            "provenance": self.provenance,
        }
