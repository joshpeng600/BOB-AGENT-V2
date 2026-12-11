"""Protected, T+1 transaction-cost-aware cross-sectional quant evaluator & promotion gate.

Implements:
- Strict T+1 execution alignment (close[t] signal earns close[t+1]/close[t] - 1)
- Equal-weight and causal Inverse-Volatility (Risk-Parity) portfolio construction
- One-way turnover & transaction cost accounting (configurable bps)
- Institutional risk attribution: RankIC, ICIR, Net/Gross Sharpe, Max Drawdown, Calmar,
  Annualized Volatility, Win Rate, Profit Factor, Market Beta (vs SPY / Equal-Weight),
  and Bailey-Lopez de Prado Deflated Sharpe Ratio (DSR) for multiple-testing correction.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np

from src.quant.data import MarketPanel
from src.quant.factors import build_strategy_signal


EULER_MASCHERONI = 0.5772156649015329
VALID_WEIGHTING_MODES = ("equal", "inv_vol")


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation to standard normal inverse CDF (error < 1.15e-9)."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def compute_deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    *,
    n_trials: int = 1,
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio probability in [0, 1].

    Adjusts observed non-annualized Sharpe for sample size, skewness, excess kurtosis,
    and multiple-testing selection bias across ``n_trials`` attempted strategies.
    """
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if sd < 1e-12:
        return 0.0
    mu = float(np.mean(arr))
    sr = mu / sd  # daily (non-annualized) Sharpe
    centered = (arr - mu) / sd
    skew = float(np.mean(centered ** 3))
    kurt = float(np.mean(centered ** 4))  # Pearson kurtosis (normal = 3.0)

    # Expected maximum daily Sharpe under n_trials independent null trials
    trials = max(1, int(n_trials))
    if trials == 1:
        sr_star = 0.0
    else:
        sr_std_null = 1.0 / math.sqrt(max(1, n - 1))
        z1 = _norm_ppf(1.0 - 1.0 / trials)
        z2 = _norm_ppf(1.0 - 1.0 / (trials * math.e))
        sr_star = sr_std_null * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr * sr)
    denom = math.sqrt(max(denom_sq, 1e-8))
    z_score = ((sr - sr_star) * math.sqrt(n - 1)) / denom
    return round(float(_norm_cdf(z_score)), 6)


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


def _causal_trailing_vol(close: np.ndarray, *, window: int = 20) -> np.ndarray:
    """Strictly causal trailing asset volatility matrix (T, N) using bars <= t only."""
    n_days, n_assets = close.shape
    ret = np.full((n_days, n_assets), np.nan, dtype=np.float64)
    ret[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
    vol = np.full((n_days, n_assets), np.nan, dtype=np.float64)
    for t in range(window, n_days):
        vol[t] = np.std(ret[t - window + 1 : t + 1], axis=0, ddof=1)
    return vol


def _target_weights(
    signal_row: np.ndarray,
    *,
    top_quantile: float = 0.25,
    market_neutral: bool = True,
    weighting_mode: str = "equal",
    vol_row: np.ndarray | None = None,
    prev_weights: np.ndarray | None = None,
    rebalance_buffer: float = 0.0,
) -> np.ndarray:
    """Convert cross-sectional signal at close of day t into unit-gross portfolio weights."""
    if weighting_mode not in VALID_WEIGHTING_MODES:
        raise ValueError(f"unsupported weighting_mode {weighting_mode!r}; expected {VALID_WEIGHTING_MODES}")
    n_assets = len(signal_row)
    weights = np.zeros(n_assets, dtype=np.float64)
    valid_idx = np.where(np.isfinite(signal_row))[0]
    if len(valid_idx) < 4:
        return weights

    def _side_weights(indices: np.ndarray, gross_budget: float) -> np.ndarray:
        if weighting_mode == "inv_vol" and vol_row is not None:
            vols = np.asarray(vol_row[indices], dtype=np.float64)
            inv = np.where(np.isfinite(vols) & (vols > 1e-5), 1.0 / np.maximum(vols, 1e-4), 1.0)
            total = float(np.sum(inv))
            if total > 1e-12:
                return gross_budget * (inv / total)
        return np.full(len(indices), gross_budget / len(indices), dtype=np.float64)

    k = max(1, int(math.floor(len(valid_idx) * top_quantile)))
    sorted_valid = valid_idx[np.argsort(signal_row[valid_idx], kind="mergesort")]
    if market_neutral:
        if 2 * k > len(valid_idx):
            k = max(1, len(valid_idx) // 2)
        longs = sorted_valid[-k:]
        shorts = sorted_valid[:k]
        weights[longs] = _side_weights(longs, 0.5)
        weights[shorts] = -_side_weights(shorts, 0.5)
    else:
        longs = sorted_valid[-k:]
        weights[longs] = _side_weights(longs, 1.0)

    if prev_weights is not None and rebalance_buffer > 0.0:
        delta = np.abs(weights - prev_weights)
        if float(np.sum(delta)) < rebalance_buffer:
            return prev_weights.copy()
    return weights


def _compute_market_beta(strategy_rets: np.ndarray, benchmark_rets: np.ndarray) -> float:
    mask = np.isfinite(strategy_rets) & np.isfinite(benchmark_rets)
    if int(np.sum(mask)) < 5:
        return 0.0
    s = strategy_rets[mask]
    b = benchmark_rets[mask]
    var_b = float(np.var(b, ddof=1))
    if var_b < 1e-12:
        return 0.0
    cov = float(np.cov(s, b, ddof=1)[0, 1])
    return round(cov / var_b, 6)


class _DailyReturn(NamedTuple):
    date: str
    gross: float
    net: float
    benchmark: float
    turnover: float
    rank_ic: float | None


def evaluate_signal(
    panel: MarketPanel,
    signal: np.ndarray,
    *,
    eval_start_idx: int,
    eval_end_idx: int,
    transaction_cost_bps: float = 10.0,
    top_quantile: float = 0.25,
    market_neutral: bool = True,
    weighting_mode: str = "equal",
    rebalance_buffer: float = 0.0,
    n_trials: int = 1,
) -> dict[str, Any]:
    """Evaluate a cross-sectional signal with strict T+1 execution and turnover cost accounting.

    Signal observed at close of day ``t`` sets portfolio weights ``w[t]`` which earn the
    next-day return ``close[t+1] / close[t] - 1``. Transaction costs are charged on one-way
    turnover ``sum(|w[t] - w[t-1]|) * (transaction_cost_bps / 10000)``.
    """
    days = _daily_returns(
        panel, signal, eval_start_idx, eval_end_idx, transaction_cost_bps,
        top_quantile, market_neutral, weighting_mode, rebalance_buffer,
    )
    return _summarize(days, transaction_cost_bps, weighting_mode, n_trials)


def _daily_returns(
    panel: MarketPanel, signal: np.ndarray, eval_start_idx: int, eval_end_idx: int,
    transaction_cost_bps: float, top_quantile: float, market_neutral: bool,
    weighting_mode: str, rebalance_buffer: float,
) -> list[_DailyReturn]:
    sig = np.asarray(signal, dtype=np.float64)
    if sig.shape != (panel.n_days, panel.n_assets):
        raise ValueError(f"signal shape mismatch: expected {(panel.n_days, panel.n_assets)}, got {sig.shape}")
    if eval_start_idx < 1 or eval_end_idx >= panel.n_days or eval_start_idx >= eval_end_idx:
        raise ValueError(f"invalid evaluation range [{eval_start_idx}, {eval_end_idx}] for n_days={panel.n_days}")

    cost_rate = float(transaction_cost_bps) / 10000.0
    prev_w = np.zeros(panel.n_assets, dtype=np.float64)
    vol_matrix = _causal_trailing_vol(panel.close, window=20) if weighting_mode == "inv_vol" else None
    spy_idx = panel.symbols.index("SPY") if "SPY" in panel.symbols else None

    days = []
    for t in range(eval_start_idx, eval_end_idx):
        next_ret = panel.close[t + 1] / np.maximum(panel.close[t], 1e-12) - 1.0
        w = _target_weights(
            sig[t],
            top_quantile=top_quantile,
            market_neutral=market_neutral,
            weighting_mode=weighting_mode,
            vol_row=None if vol_matrix is None else vol_matrix[t],
            prev_weights=prev_w,
            rebalance_buffer=rebalance_buffer,
        )
        turnover = float(np.sum(np.abs(w - prev_w)))
        gross = float(np.sum(w * next_ret))
        net = gross - turnover * cost_rate
        benchmark = float(next_ret[spy_idx]) if spy_idx is not None else float(np.mean(next_ret))
        days.append(_DailyReturn(
            panel.dates[t + 1], gross, net, benchmark, turnover, _spearman_corr(sig[t], next_ret)
        ))
        prev_w = w
    return days


def _summarize(
    days: Sequence[_DailyReturn], transaction_cost_bps: float, weighting_mode: str, n_trials: int
) -> dict[str, Any]:
    net_arr = np.asarray([day.net for day in days])
    gross_arr = np.asarray([day.gross for day in days])
    bench_arr = np.asarray([day.benchmark for day in days])
    turn_arr = np.asarray([day.turnover for day in days])
    rank_ics = [day.rank_ic for day in days if day.rank_ic is not None]
    n_obs = len(net_arr)

    nav = np.cumprod(1.0 + net_arr)
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))[1:]
    drawdowns = 1.0 - (nav / np.maximum(running_peak, 1e-12))
    max_dd = float(np.max(drawdowns)) if n_obs else 0.0

    net_std = float(np.std(net_arr, ddof=1)) if n_obs > 1 else 0.0
    gross_std = float(np.std(gross_arr, ddof=1)) if n_obs > 1 else 0.0
    net_sharpe = float(math.sqrt(252.0) * float(np.mean(net_arr)) / net_std) if net_std > 1e-12 else 0.0
    gross_sharpe = float(math.sqrt(252.0) * float(np.mean(gross_arr)) / gross_std) if gross_std > 1e-12 else 0.0
    ann_vol = float(math.sqrt(252.0) * net_std)

    total_nav = float(nav[-1]) if n_obs else 1.0
    annual_return = float(total_nav ** (252.0 / max(1, n_obs)) - 1.0) if total_nav > 0 else -1.0
    calmar = float(annual_return / max_dd) if max_dd > 1e-6 else (annual_return * 10.0)

    win_rate = float(np.mean(net_arr > 0.0)) if n_obs else 0.0
    pos_sum = float(np.sum(net_arr[net_arr > 0.0]))
    neg_sum = float(np.abs(np.sum(net_arr[net_arr < 0.0])))
    profit_factor = float(pos_sum / neg_sum) if neg_sum > 1e-12 else (10.0 if pos_sum > 0 else 0.0)
    market_beta = _compute_market_beta(net_arr, bench_arr)
    dsr = compute_deflated_sharpe_ratio(net_arr, n_trials=n_trials)

    rank_ic_mean = float(np.mean(rank_ics)) if rank_ics else 0.0
    rank_ic_std = float(np.std(rank_ics, ddof=1)) if len(rank_ics) > 1 else 0.0
    icir = float(rank_ic_mean / rank_ic_std) if rank_ic_std > 1e-12 else 0.0

    equity_curve = [
        {"date": day.date, "nav": round(float(v), 6), "drawdown": round(float(dd), 6)}
        for day, v, dd in zip(days, nav, drawdowns)
    ]

    return {
        "n_days": n_obs,
        "net_sharpe": round(net_sharpe, 6),
        "gross_sharpe": round(gross_sharpe, 6),
        "deflated_sharpe_ratio": dsr,
        "annual_return": round(annual_return, 6),
        "annual_volatility": round(ann_vol, 6),
        "total_return": round(total_nav - 1.0, 6),
        "max_drawdown": round(max_dd, 6),
        "calmar": round(calmar, 6),
        "win_rate": round(win_rate, 6),
        "profit_factor": round(profit_factor, 6),
        "market_beta": market_beta,
        "daily_turnover": round(float(np.mean(turn_arr)) if n_obs else 0.0, 6),
        "rank_ic": round(rank_ic_mean, 6),
        "icir": round(icir, 6),
        "weighting_mode": weighting_mode,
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
    n_trials: int = 1,
) -> dict[str, Any]:
    """Run expanding-window Walk-Forward OOS evaluation across all validation folds."""
    rebalance_buffer = float(strategy_spec.get("rebalance_buffer", 0.0))
    weighting_mode = str(strategy_spec.get("weighting_mode", "equal"))
    if not folds:
        raise ValueError("walk-forward evaluation requires at least one fold")

    first = int(folds[0]["eval_start_idx"])
    last = int(folds[-1]["eval_end_idx"])
    signal = np.full_like(panel.close, np.nan, dtype=np.float64)
    fitted_meta = []
    next_start = first
    for fold in folds:
        start, end = int(fold["eval_start_idx"]), int(fold["eval_end_idx"])
        train_end = int(fold["train_end_idx"])
        if start != next_start or not 0 <= train_end < start < end < panel.n_days:
            raise ValueError("walk-forward folds must be consecutive with training before evaluation")
        fitted, meta = build_strategy_signal(panel, strategy_spec, train_end_idx=train_end)
        # The outgoing model sets the last close's position. The next model
        # takes over at its first close, after that overnight return is earned.
        signal[start:end + 1] = fitted[start:end + 1]
        fitted_meta.append({"fold": int(fold["fold"]), "weighting_mode": weighting_mode, **meta})
        next_start = end + 1

    days = _daily_returns(
        panel, signal, first, last, transaction_cost_bps, top_quantile, market_neutral,
        weighting_mode, rebalance_buffer,
    )
    overall = _summarize(days, transaction_cost_bps, weighting_mode, n_trials)
    fold_results = []
    for fold in folds:
        # Attribute each return once by its realization date.
        lo = max(0, int(fold["eval_start_idx"]) - first - 1)
        hi = int(fold["eval_end_idx"]) - first
        metrics = _summarize(days[lo:hi], transaction_cost_bps, weighting_mode, n_trials)
        metrics.pop("equity_curve")
        fold_results.append({
            "fold": int(fold["fold"]), "train_end_date": fold["train_end_date"],
            "eval_start_date": fold["eval_start_date"], "eval_end_date": fold["eval_end_date"],
            **metrics,
        })
    return {
        **overall,
        "n_folds": len(fold_results),
        "net_sharpe_std": round(float(np.std([r["net_sharpe"] for r in fold_results])), 6),
        "per_fold": fold_results,
        "fitted_meta": fitted_meta,
    }


def _fold_sharpes(result: Mapping[str, Any]) -> dict[tuple, float]:
    rows = result.get("per_fold")
    if not isinstance(rows, list) or result.get("n_folds", len(rows)) != len(rows):
        return {}
    sharpes = {}
    seen_ids = set()
    previous_end = ""
    for row in rows:
        if not isinstance(row, Mapping):
            return {}
        fold = row.get("fold")
        start, end = row.get("eval_start_date"), row.get("eval_end_date")
        if (type(fold) is not int or fold in seen_ids or not isinstance(start, str)
                or not isinstance(end, str) or not previous_end < start <= end):
            return {}
        try:
            sharpe = float(row["net_sharpe"])
        except (KeyError, TypeError, ValueError):
            return {}
        if not math.isfinite(sharpe):
            return {}
        sharpes[(fold, start, end)] = sharpe
        seen_ids.add(fold)
        previous_end = end
    return sharpes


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

    base_folds = _fold_sharpes(baseline_result)
    cand_folds = _fold_sharpes(candidate_result)
    aligned = bool(cand_folds) and base_folds.keys() == cand_folds.keys()
    positive_folds = sum(cand_folds[k] > base_folds[k] for k in cand_folds) if aligned else 0
    folds_pass = aligned and positive_folds >= max(1, min_pos_folds)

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
