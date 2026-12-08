"""Deterministic learning-rate schedules for NumPy and plugin ranking trainers."""
from __future__ import annotations

import math

VALID_LR_SCHEDULES = ("constant", "cosine")


def compute_learning_rate(
    base_lr: float,
    epoch: int,
    total_epochs: int,
    *,
    schedule: str = "constant",
    min_lr_ratio: float = 0.1,
) -> float:
    """Return the learning rate for 0-based `epoch` within `total_epochs`."""
    if base_lr <= 0:
        raise ValueError("base_lr must be positive")
    if total_epochs < 1:
        raise ValueError("total_epochs must be positive")
    if schedule not in VALID_LR_SCHEDULES:
        raise ValueError(
            f"lr_schedule must be one of {VALID_LR_SCHEDULES}, got {schedule!r}"
        )
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be between 0.0 and 1.0")
    if schedule == "constant" or total_epochs == 1:
        return float(base_lr)
    clamped_epoch = min(max(int(epoch), 0), total_epochs - 1)
    progress = clamped_epoch / float(total_epochs - 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    factor = min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    return float(base_lr * factor)
