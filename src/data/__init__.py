"""C-role data contract, audit, and time-safe feature pipeline utilities."""

from .contracts import DEV_MAX_DATE, DEV_SPLITS, RawInteraction, load_dev_splits
from .feature_pipeline import encode_splits
from .feature_registry import (
    BASE_FEATURE_NAMES,
    FEATURE_REGISTRY,
    FEATURE_SPEC_BY_NAME,
    FeatureSpec,
    validate_feature_selection,
    validate_registry,
)

__all__ = [
    "BASE_FEATURE_NAMES",
    "DEV_MAX_DATE",
    "DEV_SPLITS",
    "FEATURE_REGISTRY",
    "FEATURE_SPEC_BY_NAME",
    "FeatureSpec",
    "RawInteraction",
    "encode_splits",
    "load_dev_splits",
    "validate_feature_selection",
    "validate_registry",
]
