"""Metric registry documenting direction, units, checkpoints, formulas, and limitations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal


MetricDirection = Literal["higher_is_better", "lower_is_better"]
MetricScope = Literal["per_sample", "per_sketch_multiseed", "distribution", "prefix_trajectory"]


@dataclass(frozen=True)
class MetricSpec:
    """Metadata contract for a registered SketchBelief evaluation metric."""

    name: str
    dimension: str
    direction: MetricDirection
    scope: MetricScope
    units: str
    required_inputs: List[str]
    version: str
    checkpoint_or_impl: str
    formula: str
    limitations: str


METRIC_REGISTRY: Dict[str, MetricSpec] = {
    "structural_edge_f1": MetricSpec(
        name="structural_edge_f1",
        dimension="Structural fidelity",
        direction="higher_is_better",
        scope="per_sample",
        units="F1 [0, 1]",
        required_inputs=["preprocessed_sketch", "generated_image"],
        version="1.0.0",
        checkpoint_or_impl="PyTorch 2D Sobel gradient magnitude + max-pool dilation tolerance (r=2 px @ 512x512)",
        formula="2 * P_tol * R_tol / (P_tol + R_tol), where edge masks are dilated by radius r=2 px",
        limitations="Sensitive to Sobel threshold; measures contour alignment rather than fine photorealistic texture.",
    ),
    "structural_chamfer_l1": MetricSpec(
        name="structural_chamfer_l1",
        dimension="Structural fidelity",
        direction="lower_is_better",
        scope="per_sample",
        units="pixels",
        required_inputs=["preprocessed_sketch", "generated_image"],
        version="1.0.0",
        checkpoint_or_impl="Exact 2D Felzenszwalb-Huttenlocher Euclidean distance transform on Sobel edges",
        formula="0.5 * (mean_{e in E_gen} d(e, E_sk) + mean_{e in E_sk} d(e, E_gen))",
        limitations="Spurious background edges in cluttered scenes increase distance even if foreground matches.",
    ),
    "clip_similarity": MetricSpec(
        name="clip_similarity",
        dimension="Semantic alignment",
        direction="higher_is_better",
        scope="per_sample",
        units="cosine [-1, 1]",
        required_inputs=["generated_image", "reference_caption"],
        version="1.0.0",
        checkpoint_or_impl="openai/clip-vit-base-patch32 (Transformers CLIPModel, local_files_only)",
        formula="cos(E_img(x_gen), E_txt(caption_ref))",
        limitations="Not calibrated uncertainty; unavailable offline if CLIP weights are not locally cached.",
    ),
    "dinov2_perceptual_distance": MetricSpec(
        name="dinov2_perceptual_distance",
        dimension="Perceptual similarity",
        direction="lower_is_better",
        scope="per_sample",
        units="cosine distance [0, 2]",
        required_inputs=["generated_image", "reference_image"],
        version="1.0.0",
        checkpoint_or_impl="facebook/dinov2-large (Transformers AutoModel CLS embedding, local_files_only)",
        formula="1 - cos(DINOv2_CLS(x_gen), DINOv2_CLS(x_ref))",
        limitations="Single reference photo is only one valid realization of an ambiguous sketch.",
    ),
    "lpips_distance": MetricSpec(
        name="lpips_distance",
        dimension="Perceptual similarity",
        direction="lower_is_better",
        scope="per_sample",
        units="LPIPS [0, 1+]",
        required_inputs=["generated_image", "reference_image"],
        version="1.0.0",
        checkpoint_or_impl="lpips (AlexNet/VGG; marked N/A when lpips package/weights are unavailable)",
        formula="sum_l w_l ||phi_l(x_gen) - phi_l(x_ref)||_2^2",
        limitations="Penalizes valid spatial/color variations relative to a single MS-COCO reference photo.",
    ),
    "structural_edge_recall_tol": MetricSpec(
        name="structural_edge_recall_tol",
        dimension="Structural fidelity",
        direction="higher_is_better",
        scope="per_sample",
        units="recall [0, 1]",
        required_inputs=["preprocessed_sketch", "generated_image"],
        version="1.0.0",
        checkpoint_or_impl="PyTorch 2D Sobel gradient magnitude + max-pool dilation tolerance (r=2 px @ 512x512)",
        formula="|E_sk cap Dil_r(E_gen)| / |E_sk|",
        limitations="Recall alone ignores hallucinated extra edges; interpret jointly with structural_edge_f1 and Chamfer.",
    ),
    "fid": MetricSpec(
        name="fid",
        dimension="Image quality",
        direction="lower_is_better",
        scope="distribution",
        units="Frechet distance >= 0",
        required_inputs=["generated_inception_features", "reference_inception_features"],
        version="2.0.0",
        checkpoint_or_impl="Standard unnormalized Inception-v3 pool3 (2048-d, torchvision IMAGENET1K_V1, N >= 50 guard)",
        formula="||mu_r - mu_g||_2^2 + Tr(Sigma_r + Sigma_g - 2 (Sigma_r Sigma_g)^{1/2})",
        limitations="Biased upward on small N; strictly gated at N >= 50 and paired with KID and FD_DINOv2.",
    ),
    "kid": MetricSpec(
        name="kid",
        dimension="Image quality",
        direction="lower_is_better",
        scope="distribution",
        units="MMD^2",
        required_inputs=["generated_inception_features", "reference_inception_features"],
        version="2.0.0",
        checkpoint_or_impl="Unbiased degree-3 polynomial MMD^2 over unnormalized Inception-v3 pool3 features (N >= 20 guard)",
        formula="mean_subsets MMD_u^2((1/d <phi_r, phi_g> + 1)^3)",
        limitations="Lower small-sample bias than FID, but noisy below N = 20.",
    ),
    "fd_dinov2": MetricSpec(
        name="fd_dinov2",
        dimension="Image quality",
        direction="lower_is_better",
        scope="distribution",
        units="Frechet distance >= 0",
        required_inputs=["generated_dinov2_raw_features", "reference_dinov2_raw_features"],
        version="1.0.0",
        checkpoint_or_impl="Unnormalized facebook/dinov2-large CLS Frechet distance (Stein et al., NeurIPS 2023; N >= 50 guard)",
        formula="||mu_r - mu_g||_2^2 + Tr(Sigma_r + Sigma_g - 2 (Sigma_r Sigma_g)^{1/2})",
        limitations="Must never be compared numerically to Inception-v3 FID; requires N >= 50.",
    ),
    "kd_dinov2": MetricSpec(
        name="kd_dinov2",
        dimension="Image quality",
        direction="lower_is_better",
        scope="distribution",
        units="MMD^2",
        required_inputs=["generated_dinov2_raw_features", "reference_dinov2_raw_features"],
        version="1.0.0",
        checkpoint_or_impl="Unbiased degree-3 polynomial MMD^2 over unnormalized facebook/dinov2-large CLS features (N >= 20 guard)",
        formula="mean_subsets MMD_u^2((1/d <phi_r, phi_g> + 1)^3)",
        limitations="Complements Inception KID with self-supervised semantic features.",
    ),
    "clip_sketch_image_similarity": MetricSpec(
        name="clip_sketch_image_similarity",
        dimension="Structural adherence",
        direction="higher_is_better",
        scope="per_sample",
        units="cosine [-1, 1]",
        required_inputs=["black_on_white_sketch", "generated_image"],
        version="1.0.0",
        checkpoint_or_impl="CLIP image-image cosine similarity (black-on-white sketch vs generated photo)",
        formula="cos(E_img(S_k_bow), E_img(I_gen))",
        limitations="Cross-domain cosine magnitude depends on CLIP backbone.",
    ),
    "categorical_nll": MetricSpec(
        name="categorical_nll",
        dimension="Semantic calibration",
        direction="lower_is_better",
        scope="per_sample",
        units="nats >= 0",
        required_inputs=["predicted_categorical_belief", "target_hypothesis_or_dist"],
        version="1.0.0",
        checkpoint_or_impl="Proper scoring rule for mutually exclusive categorical scene hypotheses",
        formula="-sum_{k=1}^K y_k log(p_k)",
        limitations="Applies only to normalized categorical distributions over mutually exclusive hypotheses.",
    ),
    "multilabel_brier": MetricSpec(
        name="multilabel_brier",
        dimension="Semantic calibration",
        direction="lower_is_better",
        scope="per_sample",
        units="squared error [0, 1]",
        required_inputs=["predicted_sigmoid_probs", "multihot_targets"],
        version="1.0.0",
        checkpoint_or_impl="Mean per-class binary Brier score for independent multi-label object/setting presence",
        formula="(1/C) sum_{j=1}^C (p_j - y_j)^2",
        limitations="Measures marginal presence calibration, not mutually exclusive scene belief calibration.",
    ),
    "brier_score": MetricSpec(
        name="brier_score",
        dimension="Semantic calibration",
        direction="lower_is_better",
        scope="per_sample",
        units="squared error [0, 2]",
        required_inputs=["predicted_belief", "target_distribution_or_label"],
        version="1.0.0",
        checkpoint_or_impl="Proper scoring rule over K-class probability vectors",
        formula="sum_{k=1}^K (p_k - y_k)^2",
        limitations="Requires valid human response distributions (SEVA) or ground-truth concept labels.",
    ),
    "expected_calibration_error": MetricSpec(
        name="expected_calibration_error",
        dimension="Semantic calibration",
        direction="lower_is_better",
        scope="distribution",
        units="ECE [0, 1]",
        required_inputs=["confidences", "accuracies"],
        version="1.0.0",
        checkpoint_or_impl="Equal-width 10-bin Expected Calibration Error",
        formula="sum_{m=1}^M (|B_m|/N) |acc(B_m) - conf(B_m)|",
        limitations="Bin counts can be sparse on small evaluation cohorts.",
    ),
    "within_sketch_diversity": MetricSpec(
        name="within_sketch_diversity",
        dimension="Semantic diversity",
        direction="higher_is_better",
        scope="per_sketch_multiseed",
        units="pairwise cosine distance [0, 2]",
        required_inputs=["multi_seed_generated_images"],
        version="1.0.0",
        checkpoint_or_impl="Mean pairwise 1 - cos(f(x_i), f(x_j)) across matched seeds per sketch",
        formula="(2 / (M(M-1))) sum_{i < j} (1 - cos(f_i, f_j))",
        limitations="High diversity alone can reflect loss of sketch control; interpret jointly with structural_edge_f1.",
    ),
    "prefix_consistency": MetricSpec(
        name="prefix_consistency",
        dimension="Sequential consistency",
        direction="higher_is_better",
        scope="prefix_trajectory",
        units="cosine similarity [-1, 1]",
        required_inputs=["prefix_generated_images"],
        version="1.0.0",
        checkpoint_or_impl="Adjacent-prefix feature cosine similarity across ordered stroke prefixes",
        formula="mean_{j} cos(f(x(p_j)), f(x(p_{j+1})))",
        limitations="Excessive smoothness may mask genuine semantic updates caused by informative new strokes.",
    ),
    "jensen_shannon_divergence": MetricSpec(
        name="jensen_shannon_divergence",
        dimension="Semantic coverage",
        direction="lower_is_better",
        scope="distribution",
        units="JSD (base-2) [0, 1]",
        required_inputs=["generated_label_dist", "human_interpretation_dist"],
        version="1.0.0",
        checkpoint_or_impl="Symmetric Jensen-Shannon divergence normalized by log(2) over K candidate interpretations",
        formula="0.5 * KL(P || M) + 0.5 * KL(Q || M) / log(2), M = 0.5 * (P + Q)",
        limitations="Requires repeated item-level human interpretations or small independent annotation set.",
    ),
    "sketch_image_retrieval_similarity": MetricSpec(
        name="sketch_image_retrieval_similarity",
        dimension="Structural adherence",
        direction="higher_is_better",
        scope="per_sample",
        units="cosine similarity [-1, 1]",
        required_inputs=["preprocessed_sketch", "generated_image"],
        version="1.0.0",
        checkpoint_or_impl="Cross-modal / shared-backbone sketch-image embedding cosine similarity (DINOv2-Large offline)",
        formula="cos(E(S_k), E(I_gen))",
        limitations="Domain gap between sparse line drawings and natural photos can compress raw cosine magnitudes without a dedicated SBIR encoder.",
    ),
}


def get_metric_spec(name: str) -> MetricSpec:
    if name not in METRIC_REGISTRY:
        raise KeyError(f"Unknown metric '{name}'. Registered metrics: {sorted(METRIC_REGISTRY)}")
    return METRIC_REGISTRY[name]


def list_metrics() -> List[MetricSpec]:
    return [METRIC_REGISTRY[k] for k in sorted(METRIC_REGISTRY)]
