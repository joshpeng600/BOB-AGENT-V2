"""BOB-Quant: Anti-leakage cross-sectional factor and strategy research engine."""

from .canary import run_lookahead_canary_audit
from .data import (
    DEFAULT_ETF_UNIVERSE,
    MarketPanel,
    generate_synthetic_market_panel,
    load_market_panel,
    walk_forward_fold_slices,
)
from .evaluator import (
    compute_deflated_sharpe_ratio,
    evaluate_quant_gate,
    evaluate_signal,
    evaluate_walk_forward,
)
from .factors import (
    REGISTERED_FACTORS,
    build_strategy_signal,
    compute_crash_protected_momentum,
    compute_ema_smoothed_signal,
    compute_factor,
    compute_walk_forward_ridge_alpha,
    cross_sectional_zscore,
)
from .integrity import verify_quant_protected_files
from .planner import (
    CAUSAL_FACTOR_CATALOG,
    LLMQuantStrategist,
    ProposalValidationError,
    validate_quant_proposal,
)

__all__ = [
    "DEFAULT_ETF_UNIVERSE",
    "MarketPanel",
    "REGISTERED_FACTORS",
    "build_strategy_signal",
    "compute_ema_smoothed_signal",
    "compute_factor",
    "compute_walk_forward_ridge_alpha",
    "cross_sectional_zscore",
    "evaluate_quant_gate",
    "evaluate_signal",
    "evaluate_walk_forward",
    "generate_synthetic_market_panel",
    "load_market_panel",
    "run_lookahead_canary_audit",
    "walk_forward_fold_slices",
]
