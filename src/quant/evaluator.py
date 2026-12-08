"""Protected, T+1 transaction-cost-aware cross-sectional quant evaluator & promotion gate."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from src.quant.data import MarketPanel
from src.quant.factors import build_strategy_signal


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average-tie rank transform (pure NumPy, zero scipy dependency)."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    n = len(values)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 4:
        return None
    rx = _rankdata(x[mask])
    ry = _rankdata(y[mask])
    rx -= float(np.mean(rx))
    ry -= float(np.mean(ry))
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom < 1e-12:
        return None
    return float(np.sum(rx * ry) / denom)


def _target_weights(
    signal_row: np.ndarray,
    *,
    top_quantile: float = 0.25,
    market_neutral: bool = True,
    prev_weights: np.ndarray | None = None,
    rebalance_buffer: float = 0.0,
) -> np.ndarray:
    """Convert cross-sectional signal at close of day t into unit-gross portfolio weights."""
    n_assets = len(signal_row)
    weights = np.zeros(n_assets, dtype=np.float64)
    valid_idx = np.where(np.isfinite(signal_row))[0]
    if len(valid_idx) < 4:
        return weights

    k = max(1, int(math.floor(len(valid_idx) * top_quantile)))
    sorted_valid = valid_idx[np.argsort(signal_row[valid_idx], kind="mergesort")]
    if market_neutral:
        if 2 * k > len(valid_idx):
            k = max(1, len(valid_idx) // 2)
        longs = sorted_valid[-k:]
        shorts = sorted_valid[:k]
        weights[longs] = 0.5 / k
        weights[shorts] = -0.5 / k
    else:
        longs = sorted_valid[-k:]
        weights[longs] = 1.0 / k

    if prev_weights is not None and rebalance_buffer > 0.0:
        delta = np.abs(weights - prev_weights)
        if float(np.sum(delta)) < rebalance_buffer:
            return prev_weights.copy()
    return weights


def evaluate_signal(
    panel: MarketPanel,
    signal: np.ndarray,
    *,
    eval_start_idx: int,
    eval_end_idx: int,
    transaction_cost_bps: float = 10.0,
    top_quantile: float = 0.25,
    market_neutral: bool = True,
    rebalance_buffer: float = 0.0,
) -> dict[str, Any]:
    """Evaluate a cross-sectional signal with strict T+1 execution and turnover cost accounting.

    Signal observed at close of day ``t`` sets portfolio weights ``w[t]`` which earn the
    next-day return ``close[t+1] / close[t] - 1``. Transaction costs are charged on one-way
    turnover ``sum(|w[t] - w[t-1]|) * (transaction_cost_bps / 10000)``.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.shape != (panel.n_days, panel.n_assets):
        raise ValueError(f"signal shape mismatch: expected {(panel.n_days, panel.n_assets)}, got {sig.shape}")
    if eval_start_idx < 1 or eval_end_idx >= panel.n_days or eval_start_idx >= eval_end_idx:
        raise ValueError(f"invalid evaluation range [{eval_start_idx}, {eval_end_idx}] for n_days={panel.n_days}")

    cost_rate = float(transaction_cost_bps) / 10000.0
    prev_w = np.zeros(panel.n_assets, dtype=np.float64)

    gross_rets: list[float] = []
    net_rets: list[float] = []
    turnovers: list[float] = []
    rank_ics: list[float] = []
    curve_dates: list[str] = []

    # Day t signal earns return realized on day t+1
    for t in range(eval_start_idx, eval_end_idx):
        next_ret = panel.close[t + 1] / np.maximum(panel.close[t], 1e-12) - 1.0
        w = _target_weights(
            sig[t],
            top_quantile=top_quantile,
            market_neutral=market_neutral,
            prev_weights=prev_w,
            rebalance_buffer=rebalance_buffer,
        )
        turnover = float(np.sum(np.abs(w - prev_w)))
        gross = float(np.sum(w * next_ret))
        net = gross - turnover * cost_rate
        gross_rets.append(gross)
        net_rets.append(net)
        turnovers.append(turnover)
        curve_dates.append(panel.dates[t + 1])

        ic = _spearman_corr(sig[t], next_ret)
        if ic is not None:
            rank_ics.append(ic)
        prev_w = w

    net_arr = np.asarray(net_rets, dtype=np.float64)
    gross_arr = np.asarray(gross_rets, dtype=np.float64)
    turn_arr = np.asarray(turnovers, dtype=np.float64)
    n_obs = len(net_arr)

    nav = np.cumprod(1.0 + net_arr)
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))[1:]
    drawdowns = 1.0 - (nav / np.maximum(running_peak, 1e-12))
    max_dd = float(np.max(drawdowns)) if n_obs else 0.0

    net_std = float(np.std(net_arr, ddof=1)) if n_obs > 1 else 0.0
    gross_std = float(np.std(gross_arr, ddof=1)) if n_obs > 1 else 0.0
    net_sharpe = float(math.sqrt(252.0) * float(np.mean(net_arr)) / net_std) if net_std > 1e-12 else 0.0
    gross_sharpe = float(math.sqrt(252.0) * float(np.mean(gross_arr)) / gross_std) if gross_std > 1e-12 else 0.0

    total_nav = float(nav[-1]) if n_obs else 1.0
    annual_return = float(total_nav ** (252.0 / max(1, n_obs)) - 1.0) if total_nav > 0 else -1.0
    calmar = float(annual_return / max_dd) if max_dd > 1e-6 else (annual_return * 10.0)

    rank_ic_mean = float(np.mean(rank_ics)) if rank_ics else 0.0
    rank_ic_std = float(np.std(rank_ics, ddof=1)) if len(rank_ics) > 1 else 0.0
    icir = float(rank_ic_mean / rank_ic_std) if rank_ic_std > 1e-12 else 0.0

    equity_curve = [
        {"date": dt, "nav": round(float(v), 6), "drawdown": round(float(dd), 6)}
        for dt, v, dd in zip(curve_dates, nav, drawdowns)
    ]

    return {
        "n_days": n_obs,
        "net_sharpe": round(net_sharpe, 6),
        "gross_sharpe": round(gross_sharpe, 6),
        "annual_return": round(annual_return, 6),
        "total_return": round(total_nav - 1.0, 6),
        "max_drawdown": round(max_dd, 6),
        "calmar": round(calmar, 6),
        "daily_turnover": round(float(np.mean(turn_arr)) if n_obs else 0.0, 6),
        "rank_ic": round(rank_ic_mean, 6),
        "icir": round(icir, 6),
        "transaction_cost_bps": float(transaction_cost_bps),
        "equity_curve": equity_curve,
    }


def evaluate_walk_forward(
    panel: MarketPanel,
    strategy_spec: Mapping[str, Any],
    folds: Sequence[Mapping[str, Any]],
    *,
    transaction_cost_bps: float = 10.0,
    top_quantile: float = 0.25,
    market_neutral: bool = True,
) -> dict[str, Any]:
    """Run expanding-window Walk-Forward OOS evaluation across all validation folds."""
    rebalance_buffer = float(strategy_spec.get("rebalance_buffer", 0.0))
    fold_results: list[dict[str, Any]] = []
    stitched_curve: list[dict[str, Any]] = []
    running_nav = 1.0
    running_peak = 1.0
    fitted_meta: list[dict[str, Any]] = []

    for fold in folds:
        signal, meta = build_strategy_signal(
            panel,
            strategy_spec,
            train_end_idx=int(fold["train_end_idx"]),
        )
        fitted_meta.append({"fold": int(fold["fold"]), **meta})
        res = evaluate_signal(
            panel,
            signal,
            eval_start_idx=int(fold["eval_start_idx"]),
            eval_end_idx=int(fold["eval_end_idx"]),
            transaction_cost_bps=transaction_cost_bps,
            top_quantile=top_quantile,
            market_neutral=market_neutral,
            rebalance_buffer=rebalance_buffer,
        )
        fold_curve = res.pop("equity_curve")
        prev_fold_nav = 1.0
        for pt in fold_curve:
            day_ret = (pt["nav"] / prev_fold_nav) - 1.0
            prev_fold_nav = pt["nav"]
            running_nav *= 1.0 + day_ret
            running_peak = max(running_peak, running_nav)
            dd = 1.0 - (running_nav / max(running_peak, 1e-12))
            stitched_curve.append(
                {"date": pt["date"], "nav": round(running_nav, 6), "drawdown": round(dd, 6)}
            )

        fold_results.append(
            {
                "fold": int(fold["fold"]),
                "train_end_date": fold["train_end_date"],
                "eval_start_date": fold["eval_start_date"],
                "eval_end_date": fold["eval_end_date"],
                **res,
            }
        )

    sharpes = [r["net_sharpe"] for r in fold_results]
    gross_sharpes = [r["gross_sharpe"] for r in fold_results]
    ics = [r["rank_ic"] for r in fold_results]
    icirs = [r["icir"] for r in fold_results]
    ann_rets = [r["annual_return"] for r in fold_results]
    turns = [r["daily_turnover"] for r in fold_results]
    stitched_mdd = max((pt["drawdown"] for pt in stitched_curve), default=0.0)
    stitched_total = stitched_curve[-1]["nav"] - 1.0 if stitched_curve else 0.0

    return {
        "n_folds": len(fold_results),
        "net_sharpe": round(float(np.mean(sharpes)), 6),
        "net_sharpe_std": round(float(np.std(sharpes)), 6),
        "gross_sharpe": round(float(np.mean(gross_sharpes)), 6),
        "rank_ic": round(float(np.mean(ics)), 6),
        "icir": round(float(np.mean(icirs)), 6),
        "annual_return": round(float(np.mean(ann_rets)), 6),
        "total_return": round(float(stitched_total), 6),
        "max_drawdown": round(float(stitched_mdd), 6),
        "calmar": round(
            float(np.mean(ann_rets) / stitched_mdd) if stitched_mdd > 1e-6 else float(np.mean(ann_rets) * 10.0),
            6,
        ),
        "daily_turnover": round(float(np.mean(turns)), 6),
        "per_fold": fold_results,
        "fitted_meta": fitted_meta,
        "equity_curve": stitched_curve,
    }


def evaluate_quant_gate(
    baseline_result: Mapping[str, Any],
    candidate_result: Mapping[str, Any],
    canary_audit: Mapping[str, Any],
    gate_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail-closed Role A promotion gate combining Canary, OOS Sharpe delta, IC, MDD, Turnover, and Folds."""
    require_canary = bool(gate_config.get("require_canary_pass", True))
    min_sharpe_delta = float(gate_config.get("min_sharpe_delta", 0.10))
    min_rank_ic = float(gate_config.get("min_rank_ic", 0.0))
    max_dd_limit = float(gate_config.get("max_drawdown_limit", 0.25))
    max_turnover = float(gate_config.get("max_daily_turnover", 0.60))
    min_pos_folds = int(gate_config.get("min_positive_folds", 2))

    canary_pass = bool(canary_audit.get("passed", False))
    sharpe_delta = float(candidate_result["net_sharpe"]) - float(baseline_result["net_sharpe"])
    sharpe_pass = sharpe_delta > min_sharpe_delta
    ic_pass = float(candidate_result["rank_ic"]) > min_rank_ic
    mdd_pass = float(candidate_result["max_drawdown"]) <= max_dd_limit
    turnover_pass = float(candidate_result["daily_turnover"]) <= max_turnover

    base_folds = baseline_result.get("per_fold") or []
    cand_folds = candidate_result.get("per_fold") or []
    positive_folds = sum(
        1
        for bf, cf in zip(base_folds, cand_folds)
        if float(cf["net_sharpe"]) > float(bf["net_sharpe"])
    )
    folds_pass = positive_folds >= min(min_pos_folds, len(cand_folds))

    checks = {
        "canary_pass": canary_pass if require_canary else True,
        "sharpe_delta_pass": sharpe_pass,
        "rank_ic_pass": ic_pass,
        "max_drawdown_pass": mdd_pass,
        "turnover_pass": turnover_pass,
        "walk_forward_folds_pass": folds_pass,
    }

    if require_canary and not canary_pass:
        decision = "REJECT_LOOKAHEAD"
        reason = str(canary_audit.get("reason") or "LOOKAHEAD_BIAS_DETECTED")
    elif all(checks.values()):
        decision = "KEEP"
        reason = (
            f"OOS net_sharpe improved by +{sharpe_delta:.3f} across "
            f"{positive_folds}/{len(cand_folds)} walk-forward folds with causality verified"
        )
    else:
        decision = "REJECT"
        failed = [k for k, ok in checks.items() if not ok]
        reason = f"failed promotion gate checks: {', '.join(failed)}"

    return {
        "decision": decision,
        "reason": reason,
        "net_sharpe_delta": round(sharpe_delta, 6),
        "positive_folds": positive_folds,
        "total_folds": len(cand_folds),
        "checks": checks,
    }
