"""Same-user listwise InfoNCE / softmax group sampling and epoch trainer."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.training.bpr import (
    PairCoverage,
    SameUserPairIndex,
    build_same_user_pair_index,
)
from src.training.config import ResolvedTrainingConfig


def sample_same_user_groups(
    user_ids: list[str] | np.ndarray,
    labels: np.ndarray,
    *,
    negatives_per_positive: int = 4,
    seed: int = 0,
    pair_index: SameUserPairIndex | None = None,
) -> tuple[np.ndarray, np.ndarray, PairCoverage]:
    """Return aligned positive indexes (P,) and grouped negative indexes (P, K) per user."""
    if negatives_per_positive < 1:
        raise ValueError("negatives_per_positive must be positive")
    index = (
        pair_index
        if pair_index is not None
        else build_same_user_pair_index(user_ids, labels)
    )
    total_positives = index.total_eligible_positives
    if total_positives == 0:
        raise ValueError(
            "no valid InfoNCE groups: every user is all-positive, all-negative, or empty"
        )
    rng = np.random.default_rng(seed)
    pos_out = np.empty(total_positives, dtype=np.int64)
    neg_out = np.empty((total_positives, negatives_per_positive), dtype=np.int64)
    offset = 0
    for positives, negatives in zip(index.positives_by_user, index.negatives_by_user):
        n_pos = len(positives)
        pos_out[offset : offset + n_pos] = positives
        choices = rng.integers(
            0, len(negatives), size=(n_pos, negatives_per_positive)
        )
        neg_out[offset : offset + n_pos] = negatives[choices]
        offset += n_pos
    coverage = PairCoverage(
        total_users=index.total_users,
        eligible_users=index.eligible_users,
        pair_count=total_positives * negatives_per_positive,
    )
    return pos_out, neg_out, coverage


def fit_infonce_epoch(
    model: Any,
    features: np.ndarray,
    labels: np.ndarray,
    user_ids: list[str] | np.ndarray,
    config: ResolvedTrainingConfig,
    *,
    negatives_per_positive: int = 4,
    temperature: float = 1.0,
    epoch: int = 0,
    pair_index: SameUserPairIndex | None = None,
) -> tuple[float, PairCoverage]:
    """Run one reproducible same-user listwise InfoNCE epoch."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    positive, negatives, coverage = sample_same_user_groups(
        user_ids,
        labels,
        negatives_per_positive=negatives_per_positive,
        seed=config.seed + epoch,
        pair_index=pair_index,
    )
    rng = np.random.default_rng(config.seed + epoch)
    order = rng.permutation(len(positive))
    losses: list[float] = []
    for batch_number, start in enumerate(range(0, len(order), config.batch_size)):
        if config.max_batches is not None and batch_number >= config.max_batches:
            break
        indexes = order[start : start + config.batch_size]
        pos_batch = features[positive[indexes]]
        neg_batch = features[negatives[indexes]]  # (B, K, F)
        losses.append(
            model.listwise_step(pos_batch, neg_batch, temperature=temperature)
        )
    if not losses:
        raise RuntimeError("InfoNCE training produced no batches")
    return float(np.mean(losses)), coverage
