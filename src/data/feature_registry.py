"""Feature metadata and guardrails. Add a registry entry before adding a feature."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    source_columns: tuple[str, ...]
    fit_split: str
    time_available_at: str
    dtype: str
    dimensions: int
    missing_strategy: str
    within_user_constant: bool = False

    def validate(self) -> None:
        if self.fit_split != "train":
            raise ValueError(f"{self.name}: vocabularies, buckets, and statistics must fit train only")
        if self.dimensions < 1:
            raise ValueError(f"{self.name}: dimensions must be positive")
        if self.time_available_at not in {"impression", "strictly_before_impression"}:
            raise ValueError(f"{self.name}: invalid time availability")


BASE_FEATURE_NAMES: tuple[str, ...] = (
    "user_id",
    "video_id",
    "author_id",
    "tab",
    "dur_bucket",
)

FEATURE_REGISTRY: tuple[FeatureSpec, ...] = (
    # Five canonical starter fields
    FeatureSpec("user_id", ("user_id",), "train", "impression", "categorical", 1, "UNK", True),
    FeatureSpec("video_id", ("video_id",), "train", "impression", "categorical", 1, "UNK"),
    FeatureSpec("author_id", ("video_id", "author_id"), "train", "impression", "categorical", 1, "UNK"),
    FeatureSpec("tab", ("tab",), "train", "impression", "categorical", 1, "UNK"),
    FeatureSpec("dur_bucket", ("duration_ms",), "train", "impression", "categorical", 1, "UNK"),
    # Time-safe train-fitted derived features (strictly fit on train only)
    FeatureSpec("user_activity_bucket", ("user_id",), "train", "strictly_before_impression", "categorical", 1, "UNK", True),
    FeatureSpec("video_popularity_bucket", ("video_id",), "train", "strictly_before_impression", "categorical", 1, "UNK"),
    FeatureSpec("author_popularity_bucket", ("video_id", "author_id"), "train", "strictly_before_impression", "categorical", 1, "UNK"),
    FeatureSpec("video_long_view_rate_bucket", ("video_id", "long_view"), "train", "strictly_before_impression", "categorical", 1, "UNK"),
    FeatureSpec("author_long_view_rate_bucket", ("author_id", "long_view"), "train", "strictly_before_impression", "categorical", 1, "UNK"),
    FeatureSpec("user_tab_cross", ("user_id", "tab"), "train", "impression", "categorical", 1, "UNK"),
    FeatureSpec("author_tab_cross", ("author_id", "tab"), "train", "impression", "categorical", 1, "UNK"),
    # Strictly causal rolling date-window features (strictly computed from dates < row.date in train only)
    FeatureSpec("user_past_long_view_rate_bucket", ("date", "user_id", "long_view"), "train", "strictly_before_impression", "categorical", 1, "UNK"),
    FeatureSpec("video_recent_3d_popularity_bucket", ("date", "video_id"), "train", "strictly_before_impression", "categorical", 1, "UNK"),
    FeatureSpec("author_recent_3d_long_view_rate_bucket", ("date", "author_id", "long_view"), "train", "strictly_before_impression", "categorical", 1, "UNK"),
    FeatureSpec("user_past_impression_trend_bucket", ("date", "user_id"), "train", "strictly_before_impression", "categorical", 1, "UNK"),
)

FEATURE_SPEC_BY_NAME: dict[str, FeatureSpec] = {
    spec.name: spec for spec in FEATURE_REGISTRY
}


def validate_registry(registry: tuple[FeatureSpec, ...] = FEATURE_REGISTRY) -> None:
    names = set()
    for feature in registry:
        feature.validate()
        if feature.name in names:
            raise ValueError(f"duplicate feature: {feature.name}")
        names.add(feature.name)


def validate_feature_selection(feature_names: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if not feature_names:
        raise ValueError("feature selection must contain at least one feature")
    selected: list[str] = []
    seen: set[str] = set()
    for name in feature_names:
        if not isinstance(name, str) or name not in FEATURE_SPEC_BY_NAME:
            raise ValueError(f"unregistered feature: {name!r}")
        if name in seen:
            raise ValueError(f"duplicate feature in selection: {name!r}")
        FEATURE_SPEC_BY_NAME[name].validate()
        seen.add(name)
        selected.append(name)
    return tuple(selected)
