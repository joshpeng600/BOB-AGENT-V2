"""Time-safe, train-fitted feature encoding pipeline backed by FEATURE_REGISTRY.

Preserves exact encoding parity with starter/data.py for the five base features
while enabling strictly train-fitted derived features:
- Train-only activity/popularity log buckets & leave-one-out smoothed rates
- Feature crosses (user_tab_cross, author_tab_cross)
- Strictly causal rolling date-window history features computed ONLY from
  prior train dates (< row.date), with zero same-day, future, or validation leakage.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

import numpy as np

from src.data.feature_registry import (
    BASE_FEATURE_NAMES,
    validate_feature_selection,
)

RATE_SMOOTHING_PRIOR_WEIGHT = 20.0
RATE_BUCKETS = 10
CAUSAL_FEATURE_NAMES = {
    "user_past_long_view_rate_bucket",
    "video_recent_3d_popularity_bucket",
    "author_recent_3d_long_view_rate_bucket",
    "user_past_impression_trend_bucket",
}


def _bucket_edges(durations: Sequence[float], n: int = 10) -> np.ndarray:
    return np.quantile(np.asarray(durations), np.linspace(0, 1, n + 1)[1:-1])


def _log_count_bucket(count: int) -> str:
    if count <= 0:
        return "0"
    return str(int(math.log2(count)) + 1)


def _rate_bucket(rate: float, buckets: int = RATE_BUCKETS) -> str:
    clamped = min(max(rate, 0.0), 1.0 - 1e-12)
    return str(int(clamped * buckets))


def _previous_calendar_dates(date_int: int, days: int = 3) -> tuple[int, ...]:
    base = datetime.strptime(str(date_int), "%Y%m%d")
    return tuple(int((base - timedelta(days=offset)).strftime("%Y%m%d")) for offset in range(1, days + 1))


def _inclusive_calendar_dates(end_date_int: int, days: int = 3) -> tuple[int, ...]:
    base = datetime.strptime(str(end_date_int), "%Y%m%d")
    return tuple(int((base - timedelta(days=offset)).strftime("%Y%m%d")) for offset in range(days))


def _build_causal_history_index(train_rows: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """Build strictly causal per-date prefix & 3-day rolling statistics from train only."""
    day_user_cnt: dict[int, dict[str, int]] = {}
    day_user_pos: dict[int, dict[str, int]] = {}
    day_video_cnt: dict[int, dict[str, int]] = {}
    day_author_cnt: dict[int, dict[str, int]] = {}
    day_author_pos: dict[int, dict[str, int]] = {}
    day_total_cnt: dict[int, int] = {}
    day_total_pos: dict[int, int] = {}

    for row in train_rows:
        d = int(row[0])
        uid, vid, aid, label = str(row[1]), str(row[2]), str(row[3]), int(row[6])
        uc = day_user_cnt.setdefault(d, {})
        uc[uid] = uc.get(uid, 0) + 1
        vc = day_video_cnt.setdefault(d, {})
        vc[vid] = vc.get(vid, 0) + 1
        ac = day_author_cnt.setdefault(d, {})
        ac[aid] = ac.get(aid, 0) + 1
        day_total_cnt[d] = day_total_cnt.get(d, 0) + 1
        if label:
            up = day_user_pos.setdefault(d, {})
            up[uid] = up.get(uid, 0) + 1
            ap = day_author_pos.setdefault(d, {})
            ap[aid] = ap.get(aid, 0) + 1
            day_total_pos[d] = day_total_pos.get(d, 0) + 1

    sorted_dates = sorted(day_total_cnt)
    prefix_user_cnt: dict[int, dict[str, int]] = {}
    prefix_user_pos: dict[int, dict[str, int]] = {}
    prefix_prior: dict[int, float] = {}

    running_user_cnt: dict[str, int] = {}
    running_user_pos: dict[str, int] = {}
    running_total = 0
    running_pos = 0

    for d in sorted_dates:
        # Snapshot BEFORE adding date d (strictly < d)
        prefix_user_cnt[d] = dict(running_user_cnt)
        prefix_user_pos[d] = dict(running_user_pos)
        prefix_prior[d] = (running_pos / running_total) if running_total > 0 else 0.5

        for uid, cnt in day_user_cnt[d].items():
            running_user_cnt[uid] = running_user_cnt.get(uid, 0) + cnt
        for uid, pos in day_user_pos.get(d, {}).items():
            running_user_pos[uid] = running_user_pos.get(uid, 0) + pos
        running_total += day_total_cnt[d]
        running_pos += day_total_pos.get(d, 0)

    train_max_date = sorted_dates[-1]
    final_prior = (running_pos / running_total) if running_total > 0 else 0.5
    valid_recent_dates = _inclusive_calendar_dates(train_max_date, days=3)

    return {
        "train_max_date": train_max_date,
        "day_video_cnt": day_video_cnt,
        "day_author_cnt": day_author_cnt,
        "day_author_pos": day_author_pos,
        "prefix_user_cnt": prefix_user_cnt,
        "prefix_user_pos": prefix_user_pos,
        "prefix_prior": prefix_prior,
        "final_user_cnt": running_user_cnt,
        "final_user_pos": running_user_pos,
        "final_prior": final_prior,
        "valid_recent_dates": valid_recent_dates,
    }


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

    causal = (
        _build_causal_history_index(train_rows)
        if selected_set.intersection(CAUSAL_FEATURE_NAMES)
        else None
    )

    rolling_features = {"video_recent_3d_popularity_bucket", "author_recent_3d_long_view_rate_bucket"}
    previous_dates = {}
    if causal is not None and selected_set.intersection(rolling_features):
        previous_dates = {d: _previous_calendar_dates(d) for d in causal["prefix_prior"]}

    def extract_raw(row: Sequence[Any], *, is_train: bool) -> list[str]:
        d = int(row[0])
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
            elif name == "user_past_long_view_rate_bucket":
                assert causal is not None
                key = str(uid)
                if is_train:
                    cnt = causal["prefix_user_cnt"][d].get(key, 0)
                    pos = causal["prefix_user_pos"][d].get(key, 0)
                    prior = causal["prefix_prior"][d]
                else:
                    cnt = causal["final_user_cnt"].get(key, 0)
                    pos = causal["final_user_pos"].get(key, 0)
                    prior = causal["final_prior"]
                smoothed = (pos + RATE_SMOOTHING_PRIOR_WEIGHT * prior) / (
                    cnt + RATE_SMOOTHING_PRIOR_WEIGHT
                )
                values.append(_rate_bucket(smoothed))
            elif name == "user_past_impression_trend_bucket":
                assert causal is not None
                key = str(uid)
                cnt = (
                    causal["prefix_user_cnt"][d].get(key, 0)
                    if is_train
                    else causal["final_user_cnt"].get(key, 0)
                )
                values.append(_log_count_bucket(cnt))
            elif name == "video_recent_3d_popularity_bucket":
                assert causal is not None
                key = str(vid)
                window_dates = (
                    previous_dates[d]
                    if is_train
                    else causal["valid_recent_dates"]
                )
                cnt = sum(
                    causal["day_video_cnt"].get(wd, {}).get(key, 0)
                    for wd in window_dates
                )
                values.append(_log_count_bucket(cnt))
            elif name == "author_recent_3d_long_view_rate_bucket":
                assert causal is not None
                key = str(aid)
                window_dates = (
                    previous_dates[d]
                    if is_train
                    else causal["valid_recent_dates"]
                )
                prior = causal["prefix_prior"][d] if is_train else causal["final_prior"]
                cnt = sum(
                    causal["day_author_cnt"].get(wd, {}).get(key, 0)
                    for wd in window_dates
                )
                pos = sum(
                    causal["day_author_pos"].get(wd, {}).get(key, 0)
                    for wd in window_dates
                )
                smoothed = (pos + RATE_SMOOTHING_PRIOR_WEIGHT * prior) / (
                    cnt + RATE_SMOOTHING_PRIOR_WEIGHT
                )
                values.append(_rate_bucket(smoothed))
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
