"""Pipeline adapters, diffusion guidance hooks, schedules, and diagnostic generators."""

from .base import GenerationOutput, GeneratorAdapter, ModelAssetUnavailableError
from .controlnet_adapter import ControlNetBaselineAdapter, ControlNetSDXLAdapter
from .diagnostic_generator import PyTorchCudaDiagnosticGenerator
from .belief_guidance import MIXTURE_MODES, BeliefGuidance, MixtureSchedule
from .guidance import (
    ControlNetGuidanceHook,
    GuidanceSchedule,
    apply_cfg,
    compute_gate_boundary_regularizer,
    verify_descending_timesteps,
)

__all__ = [
    "MIXTURE_MODES",
    "BeliefGuidance",
    "ControlNetBaselineAdapter",
    "ControlNetGuidanceHook",
    "ControlNetSDXLAdapter",
    "GenerationOutput",
    "GeneratorAdapter",
    "GuidanceSchedule",
    "MixtureSchedule",
    "ModelAssetUnavailableError",
    "PyTorchCudaDiagnosticGenerator",
    "apply_cfg",
    "compute_gate_boundary_regularizer",
    "verify_descending_timesteps",
]
