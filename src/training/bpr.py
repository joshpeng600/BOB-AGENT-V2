"""Reproducible same-user BPR pair sampling with cached user index and vectorized sampling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.training.config import ResolvedTrainingConfig


@dataclass(frozen=True)
class PairCoverage:
    total_users: int
    eligible_users: int
    pair_count: int

    @property
    def pairs(self) -> int:
        """Backward-compatible alias for B runner code written before the contract rename."""
        return self.pair_count

    @property
    def user_coverage(self) -> float:
        return self.eligible_users / self.total_users if self.total_users else 0.0


@dataclass(frozen=True)
class SameUserPairIndex:
    """Pre-grouped per-user positive/negative row indexes reused across epochs."""

    total_users: int
    eligible_users: int
    positives_by_user: tuple[np.ndarray, ...]
    negatives_by_user: tuple[np.ndarray, ...]
    total_eligible_positives: int

    def sample(
        self,
        *,
        negatives_per_positive: int = 1,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, PairCoverage]:
        if negatives_per_positive < 1:
            raise ValueError("negatives_per_positive must be positive")
        total_pairs = self.total_eligible_positives * negatives_per_positive
        if total_pairs == 0:
            raise ValueError(
                "no valid BPR pairs: every user is all-positive, all-negative, or the input is empty"
            )
        rng = np.random.default_rng(seed)
        positive_out = np.empty(total_pairs, dtype=np.int64)
        negative_out = np.empty(total_pairs, dtype=np.int64)
        offset = 0
        for positives, negatives in zip(self.positives_by_user, self.negatives_by_user):
            n_pos = len(positives)
            n_pairs = n_pos * negatives_per_positive
            if negatives_per_positive == 1:
                positive_out[offset : offset + n_pairs] = positives
            else:
                positive_out[offset : offset + n_pairs] = np.repeat(
                    positives, negatives_per_positive
                )
            choices = rng.integers(0, len(negatives), size=n_pairs)
            negative_out[offset : offset + n_pairs] = negatives[choices]
            offset += n_pairs
        coverage = PairCoverage(self.total_users, self.eligible_users, total_pairs)
        return positive_out, negative_out, coverage


def build_same_user_pair_index(
    user_ids: list[str] | np.ndarray,
    labels: np.ndarray,
) -> SameUserPairIndex:
    """Group positive and negative row indexes per user once for multi-epoch reuse."""
    users = np.asarray(user_ids)
    label_array = np.asarray(labels)
    if users.ndim != 1 or label_array.ndim != 1 or len(users) != len(label_array):
        raise ValueError("user_ids and labels must be aligned 1D arrays")
    if not np.isin(label_array, (0, 1)).all():
        raise ValueError("labels must contain only 0 and 1")

    pos_groups: dict[str, list[int]] = {}
    neg_groups: dict[str, list[int]] = {}
    seen_users: list[str] = []
    seen_set: set[str] = set()
    for index, (user, label) in enumerate(zip(users.tolist(), label_array.tolist())):
        key = str(user)
        if key not in seen_set:
            seen_set.add(key)
            seen_users.append(key)
        if label == 1:
            pos_groups.setdefault(key, []).append(index)
        else:
            neg_groups.setdefault(key, []).append(index)

    positives_list: list[np.ndarray] = []
    negatives_list: list[np.ndarray] = []
    total_positives = 0
    for key in seen_users:
        pos = pos_groups.get(key)
        neg = neg_groups.get(key)
        if not pos or not neg:
            continue
        pos_arr = np.asarray(pos, dtype=np.int64)
        neg_arr = np.asarray(neg, dtype=np.int64)
        positives_list.append(pos_arr)
        negatives_list.append(neg_arr)
        total_positives += len(pos_arr)

    if total_positives == 0:
        raise ValueError(
            "no valid BPR pairs: every user is all-positive, all-negative, or the input is empty"
        )
    return SameUserPairIndex(
        total_users=len(seen_users),
        eligible_users=len(positives_list),
        positives_by_user=tuple(positives_list),
        negatives_by_user=tuple(negatives_list),
        total_eligible_positives=total_positives,
    )


def sample_same_user_pairs(
    user_ids: list[str] | np.ndarray,
    labels: np.ndarray,
    *,
    negatives_per_positive: int = 1,
    seed: int = 0,
    pair_index: SameUserPairIndex | None = None,
) -> tuple[np.ndarray, np.ndarray, PairCoverage]:
    """Return aligned positive/negative row indexes sampled within each user."""
    if negatives_per_positive < 1:
        raise ValueError("negatives_per_positive must be positive")
    index = pair_index if pair_index is not None else build_same_user_pair_index(user_ids, labels)
    return index.sample(negatives_per_positive=negatives_per_positive, seed=seed)


def fit_bpr_epoch(
    model: Any,
    features: np.ndarray,
    labels: np.ndarray,
    user_ids: list[str] | np.ndarray,
    config: ResolvedTrainingConfig,
    *,
    negatives_per_positive: int = 1,
    epoch: int = 0,
    pair_index: SameUserPairIndex | None = None,
) -> tuple[float, PairCoverage]:
    """Run one reproducible BPR epoch and return mean loss plus pair coverage."""
    positive, negative, coverage = sample_same_user_pairs(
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
        losses.append(model.pairwise_step(features[positive[indexes]], features[negative[indexes]]))
    if not losses:
        raise RuntimeError("BPR training produced no batches")
    return float(np.mean(losses)), coverage
