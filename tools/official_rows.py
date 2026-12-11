"""Read KuaiRand rows in official order with the date boundary applied before labels."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

from tools.common import (
    OFFICIAL_LOG_FILES, TRAIN_START, TRAIN_END, VALID_START, VALID_END, TEST_START, TEST_END,
    ValidationError,
)

SPLITS = {
    "train": (TRAIN_START, TRAIN_END),
    "valid": (VALID_START, VALID_END),
    "test": (TEST_START, TEST_END),
}


def _log_rows(
    data_dir: Path, required: set[str], *, development_only: bool
) -> Iterator[tuple[int, dict[str, str]]]:
    for filename in OFFICIAL_LOG_FILES:
        path = data_dir / filename
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path} is missing columns: {sorted(missing)}")
            for line_number, record in enumerate(reader, start=2):
                try:
                    date = int(record["date"])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{line_number} has an invalid date") from error
                if development_only and not TRAIN_START <= date <= VALID_END:
                    raise ValidationError(f"{path}:{line_number}: date {date} outside development range")
                yield date, record


def load_splits(
    data_dir: Path, *, splits: tuple[str, ...] = ("train", "valid", "test")
) -> dict[str, list[tuple[object, ...]]]:
    """Only development splits carry labels. Test validation needs identities only."""
    ranges = {split: SPLITS[split] for split in splits}
    result: dict[str, list[tuple[object, ...]]] = {split: [] for split in splits}
    required = {"date", "user_id", "video_id"}
    if "valid" in ranges or "train" in ranges:
        required.add("long_view")
    for date, record in _log_rows(data_dir, required, development_only=False):
        for split, (lo, hi) in ranges.items():
            if lo <= date <= hi:
                label = None if split == "test" else int(record["long_view"] != "0")
                result[split].append((date, record["user_id"], record["video_id"], None, None, None, label))
                break
    return result


def load_development_rows(data_dir: Path) -> dict[str, list[tuple]]:
    """Load the starter feature tuple, rejecting raw inputs containing held-out rows."""
    with (data_dir / "video_features_basic_pure.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        authors = {row["video_id"]: row["author_id"] for row in csv.DictReader(handle)}
    required = {"date", "user_id", "video_id", "tab", "duration_ms", "long_view"}
    splits: dict[str, list[tuple]] = {"train": [], "valid": []}
    for date, row in _log_rows(data_dir, required, development_only=True):
        split = "train" if date <= SPLITS["train"][1] else "valid"
        video = row["video_id"]
        splits[split].append((
            date, row["user_id"], video, authors.get(video, "UNK"), row["tab"],
            float(row["duration_ms"]), int(row["long_view"] != "0"),
        ))
    return splits
