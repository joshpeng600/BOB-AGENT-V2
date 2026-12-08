"""Training contracts, schedules, and objectives owned by Track 2 role D."""

from .bpr import PairCoverage, SameUserPairIndex, build_same_user_pair_index, fit_bpr_epoch, sample_same_user_pairs
from .config import ResolvedTrainingConfig
from .infonce import fit_infonce_epoch, sample_same_user_groups
from .schedule import VALID_LR_SCHEDULES, compute_learning_rate
from .trainer import TrainResult, fit_pointwise

__all__ = [
    "PairCoverage",
    "ResolvedTrainingConfig",
    "SameUserPairIndex",
    "TrainResult",
    "VALID_LR_SCHEDULES",
    "build_same_user_pair_index",
    "compute_learning_rate",
    "fit_bpr_epoch",
    "fit_infonce_epoch",
    "fit_pointwise",
    "sample_same_user_groups",
    "sample_same_user_pairs",
]
