"""Strictly causal cross-sectional alpha factors and walk-forward Ridge combiner."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from src.quant.data import MarketPanel


def cross_sectional_zscore(
    matrix: np.ndarray, *, clip: float = 3.0, eps: float = 1e-12
) -> np.ndarray:
    """Row-wise (per-date) cross-sectional standardization with zero temporal leakage."""
    arr = np.asarray(matrix, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for t in range(arr.shape[0]):
        row = arr[t]
        valid = np.isfinite(row)
        if np.sum(valid) < 3:
            continue
        vals = row[valid]
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        if sd < eps:
            out[t, valid] = 0.0
        else:
            out[t, valid] = np.clip((vals - mu) / sd, -clip, clip)
    return out


def _daily_returns(close: np.ndarray) -> np.ndarray:
    ret = np.full_like(close, np.nan, dtype=np.float64)
    ret[1:] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
    return ret


def _rolling_std(ret: np.ndarray, window: int) -> np.ndarray:
    n_days, n_assets = ret.shape
    out = np.full((n_days, n_assets), np.nan, dtype=np.float64)
    for t in range(window, n_days):
        window_slice = ret[t - window + 1 : t + 1]
        out[t] = np.std(window_slice, axis=0)
    return out


def _rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    n_days, n_assets = arr.shape
    out = np.full((n_days, n_assets), np.nan, dtype=np.float64)
    for t in range(window - 1, n_days):
        out[t] = np.mean(arr[t - window + 1 : t + 1], axis=0)
    return out


def compute_momentum(panel: MarketPanel, *, lookback: int = 20) -> np.ndarray:
    """Trailing K-day price return: close[t] / close[t - K] - 1."""
    out = np.full((panel.n_days, panel.n_assets), np.nan, dtype=np.float64)
    out[lookback:] = panel.close[lookback:] / np.maximum(panel.close[:-lookback], 1e-12) - 1.0
    return cross_sectional_zscore(out)


def compute_skip_week_momentum(
    panel: MarketPanel, *, long_lookback: int = 60, skip_days: int = 5
) -> np.ndarray:
    """Jegadeesh-Titman style momentum skipping the most recent week to avoid short-term reversal."""
    out = np.full((panel.n_days, panel.n_assets), np.nan, dtype=np.float64)
    out[long_lookback:] = (
        panel.close[long_lookback - skip_days : panel.n_days - skip_days]
        / np.maximum(panel.close[: panel.n_days - long_lookback], 1e-12)
        - 1.0
    )
    return cross_sectional_zscore(out)


def compute_vol_scaled_momentum(
    panel: MarketPanel, *, lookback: int = 20, vol_window: int = 20
) -> np.ndarray:
    """Risk-adjusted momentum: trailing return divided by trailing realized volatility."""
    ret = _daily_returns(panel.close)
    vol = _rolling_std(ret, vol_window)
    raw = np.full((panel.n_days, panel.n_assets), np.nan, dtype=np.float64)
    start = max(lookback, vol_window)
    mom = panel.close[start:] / np.maximum(panel.close[start - lookback : panel.n_days - lookback], 1e-12) - 1.0
    raw[start:] = mom / np.maximum(vol[start:], 1e-4)
    return cross_sectional_zscore(raw)


def compute_short_term_reversal(panel: MarketPanel, *, lookback: int = 5) -> np.ndarray:
    """Short-horizon liquidity mean-reversion: negative trailing 5-day return."""
    out = np.full((panel.n_days, panel.n_assets), np.nan, dtype=np.float64)
    out[lookback:] = -(panel.close[lookback:] / np.maximum(panel.close[:-lookback], 1e-12) - 1.0)
    return cross_sectional_zscore(out)


def compute_low_volatility(panel: MarketPanel, *, window: int = 20) -> np.ndarray:
    """Defensive low-volatility anomaly: negative trailing 20-day return volatility."""
    ret = _daily_returns(panel.close)
    vol = _rolling_std(ret, window)
    return cross_sectional_zscore(-vol)


def compute_trend_consistency(panel: MarketPanel, *, window: int = 20) -> np.ndarray:
    """Information discreteness / Frog-in-the-Pan factor: fraction of positive days weighted by trend."""
    ret = _daily_returns(panel.close)
    pos_frac = np.full((panel.n_days, panel.n_assets), np.nan, dtype=np.float64)
    for t in range(window, panel.n_days):
        win = ret[t - window + 1 : t + 1]
        pos_frac[t] = np.mean(win > 0.0, axis=0) - np.mean(win < 0.0, axis=0)
    return cross_sectional_zscore(pos_frac)


def compute_volume_price_confirmation(
    panel: MarketPanel, *, price_window: int = 20, vol_window: int = 20
) -> np.ndarray:
    """Causal trend confirmed by abnormal relative volume (5d vs 20d mean volume)."""
    raw = np.full((panel.n_days, panel.n_assets), np.nan, dtype=np.float64)
    short_vol = _rolling_mean(panel.volume, 5)
    long_vol = _rolling_mean(panel.volume, vol_window)
    start = max(price_window, vol_window)
    mom = panel.close[start:] / np.maximum(panel.close[start - price_window : panel.n_days - price_window], 1e-12) - 1.0
    rel_vol = np.log1p(short_vol[start:] / np.maximum(long_vol[start:], 1.0))
    raw[start:] = mom * rel_vol
    return cross_sectional_zscore(raw)


def compute_ema_smoothed_signal(raw_signal: np.ndarray, *, span: int = 5) -> np.ndarray:
    """Strictly causal exponential moving average smoothing to cut turnover and cost drag."""
    if span <= 1:
        return np.asarray(raw_signal, dtype=np.float64).copy()
    alpha = 2.0 / (float(span) + 1.0)
    arr = np.asarray(raw_signal, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    prev = np.full(arr.shape[1], np.nan, dtype=np.float64)
    for t in range(arr.shape[0]):
        cur = arr[t]
        valid_cur = np.isfinite(cur)
        valid_prev = np.isfinite(prev)
        updated = prev.copy()
        both = valid_cur & valid_prev
        init_only = valid_cur & (~valid_prev)
        updated[both] = alpha * cur[both] + (1.0 - alpha) * prev[both]
        updated[init_only] = cur[init_only]
        out[t] = updated
        prev = updated
    return cross_sectional_zscore(out)


def compute_crash_protected_momentum(
    panel: MarketPanel,
    *,
    long_lookback: int = 252,
    skip_days: int = 21,
    vol_window: int = 20,
    regime_window: int = 252,
) -> np.ndarray:
    """Daniel-Moskowitz style crash-protected 12m-1m momentum (strictly causal).

    During elevated market volatility regimes (trailing 20d market volatility above its
    causal trailing median), scales down pure momentum and tilts toward trend consistency
    to mitigate post-bear momentum crashes.
    """
    mom = compute_skip_week_momentum(panel, long_lookback=long_lookback, skip_days=skip_days)
    consistency = compute_trend_consistency(panel, window=vol_window)
    ret = _daily_returns(panel.close)
    n_days = panel.n_days
    mkt_ret = np.full(n_days, np.nan, dtype=np.float64)
    mkt_ret[1:] = np.nanmean(ret[1:], axis=1)
    out = np.full((n_days, panel.n_assets), np.nan, dtype=np.float64)

    mkt_vol = np.full(n_days, np.nan, dtype=np.float64)
    for t in range(vol_window, n_days):
        win = mkt_ret[t - vol_window + 1 : t + 1]
        if np.all(np.isfinite(win)):
            mkt_vol[t] = float(np.std(win))

    for t in range(long_lookback, n_days):
        if not np.isfinite(mkt_vol[t]):
            continue
        hist_start = max(vol_window, t - regime_window + 1)
        hist_vols = mkt_vol[hist_start : t + 1]
        hist_vols = hist_vols[np.isfinite(hist_vols)]
        med_vol = float(np.median(hist_vols)) if len(hist_vols) else mkt_vol[t]
        ratio = mkt_vol[t] / max(med_vol, 1e-6)
        # Calm regime -> higher momentum weight; turbulent regime -> higher consistency weight
        w_mom = float(np.clip(1.0 / max(1.0, ratio), 0.35, 0.85))
        w_cons = 1.0 - w_mom
        m_row = mom[t]
        c_row = consistency[t]
        valid = np.isfinite(m_row) & np.isfinite(c_row)
        if np.sum(valid) >= 3:
            out[t, valid] = w_mom * m_row[valid] + w_cons * c_row[valid]
    return cross_sectional_zscore(out)


def compute_leaky_future_return(panel: MarketPanel) -> np.ndarray:
    """INTENTIONALLY LEAKY factor (peeks at t+1 close) for Look-Ahead Canary testing ONLY."""
    out = np.full((panel.n_days, panel.n_assets), np.nan, dtype=np.float64)
    out[:-1] = panel.close[1:] / np.maximum(panel.close[:-1], 1e-12) - 1.0
    return cross_sectional_zscore(out)


REGISTERED_FACTORS = {
    "mom_20d": lambda p: compute_momentum(p, lookback=20),
    "mom_60d_skip5": lambda p: compute_skip_week_momentum(p, long_lookback=60, skip_days=5),
    "mom_120d": lambda p: compute_momentum(p, lookback=120),
    "mom_252d_skip21": lambda p: compute_skip_week_momentum(p, long_lookback=252, skip_days=21),
    "crash_protected_mom_12m": lambda p: compute_crash_protected_momentum(p),
    "vol_scaled_mom_20d": lambda p: compute_vol_scaled_momentum(p, lookback=20, vol_window=20),
    "vol_scaled_mom_120d": lambda p: compute_vol_scaled_momentum(p, lookback=120, vol_window=60),
    "rev_5d": lambda p: compute_short_term_reversal(p, lookback=5),
    "low_vol_20d": lambda p: compute_low_volatility(p, window=20),
    "trend_consistency_20d": lambda p: compute_trend_consistency(p, window=20),
    "vol_price_confirm_20d": lambda p: compute_volume_price_confirmation(p, price_window=20, vol_window=20),
    "leaky_future_return": compute_leaky_future_return,
}


def compute_factor(panel: MarketPanel, factor_name: str) -> np.ndarray:
    if factor_name not in REGISTERED_FACTORS:
        raise ValueError(
            f"unknown quant factor {factor_name!r}; registered: {sorted(REGISTERED_FACTORS)}"
        )
    return REGISTERED_FACTORS[factor_name](panel)


def compute_walk_forward_ridge_alpha(
    panel: MarketPanel,
    factor_names: Sequence[str],
    *,
    train_end_idx: int,
    ridge_alpha: float = 25.0,
    horizon: int = 5,
    ema_span: int = 1,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit L2-regularized cross-sectional factor weights strictly within <= train_end_idx.

    Target at day ``t`` is the forward ``horizon``-day cross-sectionally demeaned return
    ``close[t + 1 + horizon] / close[t + 1] - 1`` (aligned to T+1 execution). Training rows
    are strictly capped at ``t <= train_end_idx - horizon - 1`` so NO label ever touches
    a price bar beyond ``train_end_idx``.
    """
    if not factor_names:
        raise ValueError("factor_names must be non-empty")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    stack = np.stack([compute_factor(panel, name) for name in factor_names], axis=-1)  # (T, N, K)
    n_days, n_assets, n_factors = stack.shape

    max_train_t = min(train_end_idx - horizon - 1, n_days - horizon - 2)
    if max_train_t < 30:
        raise ValueError(f"train_end_idx={train_end_idx} leaves insufficient causal training bars")

    # Build strictly in-sample training design matrix
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    for t in range(max_train_t + 1):
        feat_t = stack[t]  # (N, K)
        # Forward return earned by entering at t+1 close and holding `horizon` days
        fwd = panel.close[t + 1 + horizon] / np.maximum(panel.close[t + 1], 1e-12) - 1.0
        valid = np.all(np.isfinite(feat_t), axis=1) & np.isfinite(fwd)
        if np.sum(valid) < 4:
            continue
        yv = fwd[valid]
        yv = yv - float(np.mean(yv))
        x_rows.append(feat_t[valid])
        y_rows.append(yv)

    if not x_rows:
        weights = np.full(n_factors, 1.0 / n_factors, dtype=np.float64)
    else:
        X = np.vstack(x_rows)
        y = np.concatenate(y_rows)
        xtx = X.T @ X + float(ridge_alpha) * np.eye(n_factors, dtype=np.float64)
        xty = X.T @ y
        weights = np.linalg.solve(xtx, xty)
        norm = float(np.sum(np.abs(weights)))
        if norm > 1e-12:
            weights = weights / norm
        else:
            weights = np.full(n_factors, 1.0 / n_factors, dtype=np.float64)

    # Apply frozen weights causally across the timeline
    raw_combined = np.full((n_days, n_assets), np.nan, dtype=np.float64)
    for t in range(n_days):
        feat_t = stack[t]
        valid = np.all(np.isfinite(feat_t), axis=1)
        if np.sum(valid) >= 3:
            raw_combined[t, valid] = feat_t[valid] @ weights

    signal = compute_ema_smoothed_signal(
        cross_sectional_zscore(raw_combined), span=ema_span
    )
    weight_map = {name: round(float(w), 6) for name, w in zip(factor_names, weights)}
    return signal, weight_map


def build_strategy_signal(
    panel: MarketPanel,
    strategy_spec: Mapping[str, Any],
    *,
    train_end_idx: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a strategy signal array from a declarative JSON strategy specification."""
    kind = str(strategy_spec.get("kind", "single_factor"))
    ema_span = int(strategy_spec.get("ema_span", 1))

    if kind == "single_factor":
        factor_name = str(strategy_spec["factor"])
        raw = compute_factor(panel, factor_name)
        signal = compute_ema_smoothed_signal(raw, span=ema_span)
        return signal, {"kind": kind, "factor": factor_name, "ema_span": ema_span}

    if kind == "weighted_blend":
        weights_cfg = dict(strategy_spec["weights"])
        if not weights_cfg:
            raise ValueError("weighted_blend requires non-empty weights")
        total = sum(abs(float(v)) for v in weights_cfg.values()) or 1.0
        acc = np.zeros((panel.n_days, panel.n_assets), dtype=np.float64)
        valid_mask = np.ones((panel.n_days, panel.n_assets), dtype=bool)
        for name, weight in weights_cfg.items():
            f = compute_factor(panel, str(name))
            valid_mask &= np.isfinite(f)
            acc += (float(weight) / total) * np.where(np.isfinite(f), f, 0.0)
        acc = np.where(valid_mask, acc, np.nan)
        signal = compute_ema_smoothed_signal(cross_sectional_zscore(acc), span=ema_span)
        return signal, {"kind": kind, "weights": weights_cfg, "ema_span": ema_span}

    if kind == "walk_forward_ridge":
        if train_end_idx is None:
            raise ValueError("walk_forward_ridge requires an explicit train_end_idx")
        factors = [str(f) for f in strategy_spec["factors"]]
        ridge_alpha = float(strategy_spec.get("ridge_alpha", 25.0))
        horizon = int(strategy_spec.get("horizon", 5))
        signal, fitted = compute_walk_forward_ridge_alpha(
            panel,
            factors,
            train_end_idx=train_end_idx,
            ridge_alpha=ridge_alpha,
            horizon=horizon,
            ema_span=ema_span,
        )
        return signal, {
            "kind": kind,
            "factors": factors,
            "ridge_alpha": ridge_alpha,
            "horizon": horizon,
            "ema_span": ema_span,
            "fitted_weights": fitted,
        }

    raise ValueError(f"unsupported strategy kind: {kind!r}")
