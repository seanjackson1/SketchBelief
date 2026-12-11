"""Dataset manifest, preprocessing, grouped splitting, and dataset adapters."""

from .fscoco import DatasetNotFoundError, load_fscoco_records
from .manifest import (
    ManifestRecord,
    ManifestValidationReport,
    compute_manifest_hash,
    compute_manifest_hashes,
    read_manifest,
    validate_manifest,
    write_manifest,
)
from .preprocessing import (
    CoordinateTransform,
    extract_stroke_prefix,
    load_stroke_data,
    preprocess_reference_image,
    preprocess_sketch,
)
from .seva import load_seva_records
from .splits import create_grouped_splits, sample_cohort
from .synthetic import generate_synthetic_fixture_dataset

__all__ = [
    "CoordinateTransform",
    "DatasetNotFoundError",
    "ManifestRecord",
    "ManifestValidationReport",
    "compute_manifest_hash",
    "compute_manifest_hashes",
    "create_grouped_splits",
    "extract_stroke_prefix",
    "generate_synthetic_fixture_dataset",
    "load_fscoco_records",
    "load_seva_records",
    "load_stroke_data",
    "preprocess_reference_image",
    "preprocess_sketch",
    "read_manifest",
    "sample_cohort",
    "validate_manifest",
    "write_manifest",
]
