"""Base model adapter interfaces and structured asset error types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from PIL import Image


class ModelAssetUnavailableError(RuntimeError):
    """Raised when required model packages (diffusers) or checkpoints are unavailable locally."""


@dataclass
class GenerationOutput:
    """Output image and generation telemetry returned by any GeneratorAdapter."""

    image: Image.Image
    metadata: Dict[str, Any] = field(default_factory=dict)


class GeneratorAdapter(ABC):
    """Unified interface for baseline ControlNet and SketchBelief generators."""

    @abstractmethod
    def model_info(self) -> Dict[str, Any]:
        """Return model identifier, revision, dtype, scheduler, and backend metadata."""

    @abstractmethod
    def generate(
        self,
        sketch: Image.Image,
        prompt: str,
        seed: int,
        config: Dict[str, Any],
        guidance_hook: Optional[Any] = None,
    ) -> GenerationOutput:
        """Generate a conditioned image given a preprocessed sketch, prompt, and seed."""
