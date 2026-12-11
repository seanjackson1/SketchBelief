"""Offline unit tests for semantic beliefs, spatial confidence maps, schedules, and CFG gating invariants."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from sketchbelief.beliefs import (
    CategoricalBelief,
    SpatialConfidenceMap,
    exact_euclidean_distance_transform,
)
from sketchbelief.models import (
    ControlNetGuidanceHook,
    GuidanceSchedule,
    PyTorchCudaDiagnosticGenerator,
    apply_cfg,
    compute_gate_boundary_regularizer,
    verify_descending_timesteps,
)


def test_categorical_belief_entropy_and_sampling() -> None:
    uniform = CategoricalBelief.uniform(["cat", "dog", "bird", "car"])
    assert uniform.entropy() == pytest.approx(math.log(4), abs=1e-8)
    assert uniform.normalized_entropy() == pytest.approx(1.0, abs=1e-8)

    one_hot = CategoricalBelief.from_probs({"cat": 1.0, "dog": 0.0, "bird": 0.0})
    assert one_hot.entropy() == pytest.approx(0.0, abs=1e-8)
    assert one_hot.normalized_entropy() == pytest.approx(0.0, abs=1e-8)

    singleton = CategoricalBelief.from_probs({"house": 1.0})
    assert singleton.entropy() == pytest.approx(0.0, abs=1e-8)
    assert singleton.normalized_entropy() == pytest.approx(0.0, abs=1e-8)

    # Zero-probability concepts are never sampled
    c1, p1 = one_hot.sample_concept(seed=77)
    c2, p2 = one_hot.sample_concept(seed=77)
    assert c1 == c2 == "cat"
    assert p1 == p2 == 1.0

    # Repeatable deterministic sampling on ambiguous belief
    amb = CategoricalBelief.from_probs({"a": 0.5, "b": 0.3, "c": 0.2})
    assert amb.sample_concept(seed=999) == amb.sample_concept(seed=999)

    with pytest.raises(ValueError, match="Negative probability|nonnegative"):
        CategoricalBelief.from_probs({"a": -0.1, "b": 1.1})

    ood = CategoricalBelief.with_ood_mass({"a": 0.02, "b": 0.02, "c": 0.02}, ood_threshold=0.5)
    assert "<unk>" in ood.concepts

    # Shuffled weights preserve entropy while deterministically permuting mass across concepts
    skewed = CategoricalBelief.from_probs({"house": 0.80, "tree": 0.15, "car": 0.04, "boat": 0.01})
    shuf1 = skewed.shuffle_weights(seed=42)
    shuf2 = skewed.shuffle_weights(seed=42)
    assert shuf1.entropy() == pytest.approx(skewed.entropy(), abs=1e-8)
    assert np.allclose(shuf1.probs, shuf2.probs)
    assert shuf1.concepts == skewed.concepts


def test_gate_boundary_regularizer() -> None:
    zeros = torch.zeros((1, 1, 16, 16))
    ones = torch.ones((1, 1, 16, 16))
    interior = torch.full((1, 1, 16, 16), 0.5)
    assert float(compute_gate_boundary_regularizer(zeros).item()) > 0.0
    assert float(compute_gate_boundary_regularizer(ones).item()) > 0.0
    assert float(compute_gate_boundary_regularizer(interior).item()) == pytest.approx(0.0, abs=1e-8)


def test_exact_edt_and_spatial_confidence_resizing_dtypes() -> None:
    mask = np.zeros((11, 11), dtype=bool)
    mask[5, 5] = True
    dist = exact_euclidean_distance_transform(mask)
    assert dist[5, 5] == pytest.approx(0.0, abs=1e-6)
    assert dist[5, 8] == pytest.approx(3.0, abs=1e-6)
    assert dist[8, 9] == pytest.approx(5.0, abs=1e-6)

    # Non-square batch > 1 and multiple dtypes
    sk_batch = torch.zeros((3, 3, 192, 256), dtype=torch.float32)
    sk_batch[:, :, 96, 128] = 1.0
    cmap = SpatialConfidenceMap.from_sketch_distance(sk_batch, sigma_px=16.0, c_min=0.2)
    assert cmap.shape == (3, 1, 192, 256)
    assert float(cmap.tensor[:, :, 96, 128].min().item()) == pytest.approx(1.0, abs=1e-5)

    for dt in (torch.float32, torch.float16, torch.bfloat16):
        resized = cmap.resize_to_feature_map(target_h=24, target_w=32, dtype=dt, device="cpu")
        assert resized.shape == (3, 1, 24, 32)
        assert resized.dtype == dt
        assert not torch.isnan(resized).any()
        assert float(resized.min().item()) >= 0.0
        assert float(resized.max().item()) <= 1.0

    if torch.cuda.is_available():
        resized_cuda = cmap.resize_to_feature_map(target_h=24, target_w=32, dtype=torch.float16, device="cuda:0")
        assert resized_cuda.device.type == "cuda"
        assert not torch.isnan(resized_cuda).any()


def test_schedule_orientation_and_residual_gating_equivalence() -> None:
    verify_descending_timesteps([999, 750, 500, 250, 0])
    with pytest.raises(ValueError, match="descending"):
        verify_descending_timesteps([0, 250, 500, 999])

    sched = GuidanceSchedule(schedule_type="linear_decay", base_scale=1.0, min_scale=0.2, t_max=999.0, t_min=0.0)
    assert sched.scale_at(999.0) == pytest.approx(1.0, abs=1e-6)  # high noise start
    assert sched.scale_at(0.0) == pytest.approx(0.2, abs=1e-6)    # low noise end

    # All-ones confidence map + fixed schedule == identity on [uncond, cond] CFG batch
    down_res = [torch.randn(2, 4, 32, 48), torch.randn(2, 4, 16, 24)]
    mid_res = torch.randn(2, 4, 8, 12)
    hook_ones = ControlNetGuidanceHook(
        schedule=GuidanceSchedule(schedule_type="fixed", base_scale=1.0),
        confidence_map=SpatialConfidenceMap.all_ones(1, 64, 96),
    )
    mod_down, mod_mid = hook_ones.modulate_residuals(down_res, mid_res, timestep=500.0, is_cfg_doubled=True)
    for orig, mod in zip(down_res, mod_down):
        assert torch.allclose(orig, mod, atol=1e-6)
    assert torch.allclose(mid_res, mod_mid, atol=1e-6)

    # All-zeros confidence map zeroes only the control residuals
    hook_zero = ControlNetGuidanceHook(
        schedule=GuidanceSchedule(schedule_type="fixed", base_scale=1.0),
        confidence_map=SpatialConfidenceMap.all_zeros(1, 64, 96),
    )
    z_down, z_mid = hook_zero.modulate_residuals(down_res, mid_res, timestep=500.0, is_cfg_doubled=True)
    for mod in z_down:
        assert torch.all(mod == 0.0)
    assert torch.all(z_mid == 0.0)

    # CFG equation check
    eu = torch.ones((1, 4, 8, 8))
    ec = torch.full((1, 4, 8, 8), 3.0)
    assert torch.allclose(apply_cfg(eu, ec, 7.5), torch.full((1, 4, 8, 8), 16.0))


def test_generator_integration_hook_equivalence_and_zero_gating() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gen = PyTorchCudaDiagnosticGenerator(device=device, dtype="float32")
    sk = Image.new("RGB", (256, 256), (0, 0, 0))
    d = ImageDraw.Draw(sk)
    d.line([(40, 40), (200, 200)], fill=(255, 255, 255), width=5)

    cfg = {"resolution": 256, "num_inference_steps": 6, "guidance_scale": 7.5, "controlnet_conditioning_scale": 1.0}
    out_plain = gen.generate(sk, "a house", seed=42, config=cfg, guidance_hook=None)

    hook_ones = ControlNetGuidanceHook(
        schedule=GuidanceSchedule(schedule_type="fixed", base_scale=1.0),
        confidence_map=SpatialConfidenceMap.all_ones(1, 256, 256, device=device),
    )
    out_ones = gen.generate(sk, "a house", seed=42, config=cfg, guidance_hook=hook_ones)
    arr_plain = np.asarray(out_plain.image, dtype=np.int16)
    arr_ones = np.asarray(out_ones.image, dtype=np.int16)
    assert int(np.max(np.abs(arr_plain - arr_ones))) == 0


def test_hard_cutoff_schedule_and_spatial_gate_net() -> None:
    from sketchbelief.models.spatial_gate import SpatialGateNet

    sched = GuidanceSchedule(schedule_type="hard_cutoff", base_scale=0.6, min_scale=0.0, cutoff_fraction=0.4)
    assert sched.scale_at(900.0) == pytest.approx(0.6)
    assert sched.scale_at(200.0) == pytest.approx(0.0)

    net = SpatialGateNet(base_ch=8).eval()
    sk = torch.zeros((1, 3, 512, 512), dtype=torch.float32)
    sk[:, :, 100:200, 100:104] = 1.0
    conf = net.predict_confidence(sk, c_min=0.15, off_stroke_default=0.5)
    assert conf.shape == (1, 1, 512, 512)
    assert float(conf.min().item()) >= 0.15 - 1e-5
    assert float(conf.max().item()) <= 1.0 + 1e-5
