"""Unit tests for the annealed hypothesis mixture. No diffusion checkpoint is loaded."""

from __future__ import annotations

import torch

from sketchbelief.beliefs import CategoricalBelief
from sketchbelief.models.belief_guidance import (
    BeliefGuidance,
    MixtureSchedule,
    anneal_temperature,
    belief_spec_from_record,
    denoising_progress,
    effective_support,
    mix_predictions,
    prune_dust,
    shuffle_scores,
    softmax_weights,
)


def test_cold_temperature_matches_categorical_argmax() -> None:
    scores = [0.11, 0.28, 0.19, 0.07]
    temperature = 0.0313
    belief = CategoricalBelief.from_logits(["a", "b", "c", "d"], scores, temperature=temperature)
    weights = softmax_weights(torch.tensor(scores), temperature)
    assert int(torch.argmax(weights)) == belief.concepts.index(belief.map_concept()[0])


def test_softmax_stays_fp32_for_fp16_scores() -> None:
    scores = torch.tensor([0.3, 0.1, 0.2], dtype=torch.float16)
    weights = softmax_weights(scores, 0.0313)
    assert weights.dtype == torch.float32
    assert torch.allclose(weights, softmax_weights(scores.float(), 0.0313))
    assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-6)


def test_large_temperature_is_near_uniform() -> None:
    weights = softmax_weights(torch.tensor([0.2, -0.4, 0.7, 0.1]), temperature=1e6)
    assert torch.allclose(weights, torch.full((4,), 0.25), atol=1e-4)


def test_dust_pruning_drops_a_thousandth_and_renormalizes() -> None:
    pruned = prune_dust(torch.tensor([0.6, 0.399, 0.001]), threshold=0.02)
    assert float(pruned[2]) == 0.0
    assert torch.allclose(pruned.sum(), torch.tensor(1.0))
    assert abs(float(pruned[0]) - 0.6 / 0.999) < 1e-5


def test_shuffle_preserves_multiset_and_moves_a_unique_map() -> None:
    scores = torch.tensor([0.05, 0.91, 0.2, 0.14])
    shuffled = shuffle_scores(scores, seed=7)
    assert sorted(float(v) for v in shuffled.tolist()) == sorted(float(v) for v in scores.tolist())
    assert int(torch.argmax(shuffled)) != int(torch.argmax(scores))
    assert torch.equal(shuffled, shuffle_scores(scores, seed=7))


def test_identical_predictions_mix_to_themselves() -> None:
    predictions = torch.ones(3, 2, 2, dtype=torch.float16)
    mixed = mix_predictions(predictions, torch.tensor([0.2, 0.5, 0.3]))
    assert mixed.dtype == torch.float16
    assert torch.allclose(mixed.float(), torch.ones(2, 2))


def test_anneal_endpoints_and_progress() -> None:
    assert anneal_temperature(0.0, 0.4, 0.0313, 0.2, 0.7) == 0.4
    assert anneal_temperature(0.2, 0.4, 0.0313, 0.2, 0.7) == 0.4
    assert abs(anneal_temperature(0.45, 0.4, 0.0313, 0.2, 0.7) - (0.4 + 0.0313) / 2) < 1e-6
    assert anneal_temperature(1.0, 0.4, 0.0313, 0.2, 0.7) == 0.0313
    assert denoising_progress(0, 20) == 0.0
    assert denoising_progress(19, 20) == 1.0


def test_peaked_cold_belief_collapses() -> None:
    guidance = BeliefGuidance([1.0, 0.0, 0.0], MixtureSchedule(mode="map_cold", t_cold=0.0313))
    _index, weights, collapsed, neff = guidance.live(0.0)
    assert collapsed
    assert neff < 1.05
    assert int(_index[0]) == 0
    assert torch.allclose(weights, torch.ones(1))


def test_uniform_keeps_the_full_pool() -> None:
    guidance = BeliefGuidance([0.2, 0.9, 0.1, 0.4, 0.3], MixtureSchedule(mode="uniform"))
    index, weights, collapsed, neff = guidance.live(0.9)
    assert not collapsed
    assert index.numel() == 5
    assert abs(neff - 5.0) < 1e-4
    assert torch.allclose(weights, torch.full((5,), 0.2))


def test_belief_spec_reads_guidance_block() -> None:
    spec = belief_spec_from_record(
        ["a photo of a cat", "a photo of a dog"],
        [0.31, 0.22],
        {
            "belief_sampling_mode": "shuffle_scores",
            "belief_t_hot": 0.1,
            "belief_u_hold": 0.0,
            "belief_u_commit": 0.5,
            "residual_policy": "map_text",
        },
        sample_seed=3,
    )
    assert spec["mode"] == "shuffle_scores"
    assert spec["t_hot"] == 0.1
    assert spec["shuffle_seed"] == 3
    assert spec["residual_policy"] == "map_text"
    assert spec["prompts"][0].startswith("a photo")


def test_effective_support_of_one_hot_is_one() -> None:
    assert abs(effective_support(torch.tensor([1.0, 0.0, 0.0])) - 1.0) < 1e-6
