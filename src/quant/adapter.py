"""TaskAdapter plugin connecting BOB-Quant to BOB-AGENT-V2's generic orchestration layer."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.quant.data import load_market_panel
from src.quant.evaluator import evaluate_signal
from tools.orchestrator.task_plugin import TaskAdapter, register_task_adapter


class QuantCrossSectionalAlphaAdapter(TaskAdapter):
    """Cross-sectional ETF/equity alpha adapter with T+1 execution & anti-leakage guard."""

    adapter_id = "quant_cross_sectional_alpha"

    def __init__(
        self,
        *,
        max_date: str = "2024-06-30",
        transaction_cost_bps: float = 10.0,
        top_quantile: float = 0.25,
        market_neutral: bool = True,
    ) -> None:
        self.max_date = max_date
        self.transaction_cost_bps = transaction_cost_bps
        self.top_quantile = top_quantile
        self.market_neutral = market_neutral

    def load_development_splits(self, data_dir: Path) -> dict[str, list[Any]]:
        panel = load_market_panel(data_dir, max_date=self.max_date, allow_test=False)
        split_idx = int(panel.n_days * 0.75)
        return {
            "train": [{"panel": panel, "start_idx": 0, "end_idx": split_idx - 1}],
            "valid": [{"panel": panel, "start_idx": split_idx, "end_idx": panel.n_days - 1}],
        }

    def evaluate_validation(
        self, valid_rows: Sequence[Any], scores: Sequence[float]
    ) -> dict[str, float]:
        if not valid_rows or not isinstance(valid_rows[0], dict) or "panel" not in valid_rows[0]:
            raise ValueError("QuantCrossSectionalAlphaAdapter expects panel slice metadata in valid_rows")
        meta = valid_rows[0]
        panel = meta["panel"]
        signal = np.asarray(scores, dtype=np.float64).reshape(panel.n_days, panel.n_assets)
        metrics = evaluate_signal(
            panel,
            signal,
            eval_start_idx=int(meta["start_idx"]),
            eval_end_idx=int(meta["end_idx"]),
            transaction_cost_bps=self.transaction_cost_bps,
            top_quantile=self.top_quantile,
            market_neutral=self.market_neutral,
        )
        return {
            "primary": float(metrics["net_sharpe"]),
            "net_sharpe": float(metrics["net_sharpe"]),
            "rank_ic": float(metrics["rank_ic"]),
            "icir": float(metrics["icir"]),
            "annual_return": float(metrics["annual_return"]),
            "max_drawdown": float(metrics["max_drawdown"]),
            "daily_turnover": float(metrics["daily_turnover"]),
        }


register_task_adapter(QuantCrossSectionalAlphaAdapter())
