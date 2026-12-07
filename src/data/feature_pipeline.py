"""Time-safe, train-fitted feature encoding pipeline backed by FEATURE_REGISTRY.

Preserves exact encoding parity with starter/data.py for the five base features
while enabling strictly train-fitted derived features (activity/popularity log
buckets, leave-one-out smoothed long-view rate buckets, and feature crosses)
without ever touching validation or held-out test labels.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from src.data.feature_registry import (
    BASE_FEATURE_NAMES,
    validate_feature_selection,
)

RATE_SMOOTHING_PRIOR_WEIGHT = 20.0
RATE_BUCKETS = 10


def _bucket_edges(durations: Sequence[float], n: int = 10) -> np.ndarray:
    return np.quantile(np.asarray(durations), np.linspace(0, 1, n + 1)[1:-1])


def _log_count_bucket(count: int) -> str:
    if count <= 0:
        return "0"
    return str(int(math.log2(count)) + 1)


def _rate_bucket(rate: float, buckets: int = RATE_BUCKETS) -> str:
    clamped = min(max(rate, 0.0), 1.0 - 1e-12)
    return str(int(clamped * buckets))


def encode_splits(
    splits: Mapping[str, Sequence[Sequence[Any]]],
    feature_names: Sequence[str] = BASE_FEATURE_NAMES,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, list[str]]], int]:
    """Encode train/valid splits using strictly train-fitted vocabularies & stats."""
    selected = validate_feature_selection(list(feature_names))
    if "train" not in splits:
        raise ValueError("splits must contain 'train'")
    train_rows = splits["train"]
    if not train_rows:
        raise ValueError("train split must be non-empty")

    selected_set = set(selected)
    dur_edges = (
        _bucket_edges([float(row[5]) for row in train_rows])
        if "dur_bucket" in selected_set
        else None
    )

    user_counts: dict[str, int] = {}
    video_counts: dict[str, int] = {}
    author_counts: dict[str, int] = {}
    video_pos: dict[str, int] = {}
    author_pos: dict[str, int] = {}
    global_pos = 0

    need_counts = bool(
        selected_set.intersection(
            {
                "user_activity_bucket",
                "video_popularity_bucket",
                "author_popularity_bucket",
                "video_long_view_rate_bucket",
                "author_long_view_rate_bucket",
            }
        )
    )
    if need_counts:
        for row in train_rows:
            uid, vid, aid, label = str(row[1]), str(row[2]), str(row[3]), int(row[6])
            user_counts[uid] = user_counts.get(uid, 0) + 1
            video_counts[vid] = video_counts.get(vid, 0) + 1
            author_counts[aid] = author_counts.get(aid, 0) + 1
            if label:
                global_pos += 1
                video_pos[vid] = video_pos.get(vid, 0) + 1
                author_pos[aid] = author_pos.get(aid, 0) + 1
    global_prior = global_pos / len(train_rows) if train_rows else 0.0

    def extract_raw(row: Sequence[Any], *, is_train: bool) -> list[str]:
        uid = row[1]
        vid = row[2]
        aid = row[3]
        tab = row[4]
        values: list[str] = []
        for name in selected:
            if name == "user_id":
                values.append(uid)
            elif name == "video_id":
                values.append(vid)
            elif name == "author_id":
                values.append(aid)
            elif name == "tab":
                values.append(tab)
            elif name == "dur_bucket":
                assert dur_edges is not None
                values.append(str(int(np.searchsorted(dur_edges, float(row[5])))))
            elif name == "user_activity_bucket":
                values.append(_log_count_bucket(user_counts.get(str(uid), 0)))
            elif name == "video_popularity_bucket":
                values.append(_log_count_bucket(video_counts.get(str(vid), 0)))
            elif name == "author_popularity_bucket":
                values.append(_log_count_bucket(author_counts.get(str(aid), 0)))
            elif name == "video_long_view_rate_bucket":
                key = str(vid)
                cnt = video_counts.get(key, 0)
                pos = video_pos.get(key, 0)
                if is_train and cnt > 0:
                    cnt -= 1
                    pos -= int(row[6])
                smoothed = (
                    pos + RATE_SMOOTHING_PRIOR_WEIGHT * global_prior
                ) / (cnt + RATE_SMOOTHING_PRIOR_WEIGHT)
                values.append(_rate_bucket(smoothed))
            elif name == "author_long_view_rate_bucket":
                key = str(aid)
                cnt = author_counts.get(key, 0)
                pos = author_pos.get(key, 0)
                if is_train and cnt > 0:
                    cnt -= 1
                    pos -= int(row[6])
                smoothed = (
                    pos + RATE_SMOOTHING_PRIOR_WEIGHT * global_prior
                ) / (cnt + RATE_SMOOTHING_PRIOR_WEIGHT)
                values.append(_rate_bucket(smoothed))
            elif name == "user_tab_cross":
                values.append(f"{uid}|{tab}")
            elif name == "author_tab_cross":
                values.append(f"{aid}|{tab}")
            else:  # pragma: no cover - guarded by validate_feature_selection
                raise ValueError(f"unsupported feature extractor: {name}")
        return values

    vocabs: list[dict[str, int]] = [{} for _ in selected]
    for row in train_rows:
        for i, val in enumerate(extract_raw(row, is_train=True)):
            if val not in vocabs[i]:
                vocabs[i][val] = len(vocabs[i])

    unk = [len(v) for v in vocabs]
    field_dims = [len(v) + 1 for v in vocabs]
    offsets = np.cumsum([0] + field_dims[:-1]).astype(np.int32)

    encoded: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    for split_name, rows in splits.items():
        is_train = split_name == "train"
        X = np.empty((len(rows), len(selected)), dtype=np.int32)
        y = np.empty(len(rows), dtype=np.float32)
        users: list[str] = []
        for idx, row in enumerate(rows):
            for i, val in enumerate(extract_raw(row, is_train=is_train)):
                X[idx, i] = vocabs[i].get(val, unk[i]) + offsets[i]
            y[idx] = row[6]
            users.append(row[1])
        encoded[split_name] = (X, y, users)
    return encoded, int(sum(field_dims))
