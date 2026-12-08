"""Role E Automated Look-Ahead Bias Canary Auditor.

Perturbs all OHLCV data strictly AFTER multiple probe timestamps ``t_probe`` and
verifies that every factor/signal value at ``t <= t_probe`` remains bit-for-bit
invariant. Any deviation immediately fails closed as ``LOOKAHEAD_BIAS_DETECTED``.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from src.quant.data import MarketPanel


def run_lookahead_canary_audit(
    panel: MarketPanel,
    signal_fn: Callable[[MarketPanel], np.ndarray],
    *,
    probe_indices: Sequence[int] | None = None,
    atol: float = 1e-10,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run automated future-perturbation causality verification on a signal generator."""
    n_days = panel.n_days
    if n_days < 40:
        raise ValueError("panel too short for look-ahead canary audit")

    if probe_indices is None:
        probes = sorted(
            {
                max(25, int(n_days * 0.45)),
                max(30, int(n_days * 0.70)),
                max(35, min(n_days - 5, int(n_days * 0.90))),
            }
        )
    else:
        probes = [int(p) for p in probe_indices if 1 <= int(p) < n_days - 1]
    if not probes:
        raise ValueError("no valid probe_indices inside panel range")

    baseline_signal = np.asarray(signal_fn(panel), dtype=np.float64)
    if baseline_signal.shape != (panel.n_days, panel.n_assets):
        return {
            "passed": False,
            "probes_checked": 0,
            "max_abs_diff": float("inf"),
            "first_violation_date": None,
            "reason": f"INVALID_SIGNAL_SHAPE: expected {(panel.n_days, panel.n_assets)}, got {baseline_signal.shape}",
        }

    rng = np.random.default_rng(seed)
    worst_diff = 0.0
    first_violation_date: str | None = None

    for t_probe in probes:
        future_len = n_days - (t_probe + 1)
        if future_len <= 0:
            continue

        # Apply dramatic random multiplicative shocks strictly to bars t > t_probe
        price_shock = rng.uniform(0.45, 1.95, size=(future_len, panel.n_assets))
        vol_shock = rng.uniform(0.1, 8.0, size=(future_len, panel.n_assets))

        p_close = panel.close.copy()
        p_open = panel.open_.copy()
        p_high = panel.high.copy()
        p_low = panel.low.copy()
        p_vol = panel.volume.copy()

        p_close[t_probe + 1 :] *= price_shock
        p_open[t_probe + 1 :] *= price_shock
        p_high[t_probe + 1 :] *= price_shock
        p_low[t_probe + 1 :] *= price_shock
        p_vol[t_probe + 1 :] *= vol_shock

        perturbed = panel.copy_with_arrays(
            close=p_close,
            open_=p_open,
            high=p_high,
            low=p_low,
            volume=p_vol,
        )
        perturbed_signal = np.asarray(signal_fn(perturbed), dtype=np.float64)
        if perturbed_signal.shape != baseline_signal.shape:
            return {
                "passed": False,
                "probes_checked": len(probes),
                "max_abs_diff": float("inf"),
                "first_violation_date": panel.dates[t_probe],
                "reason": "LOOKAHEAD_BIAS_DETECTED: signal shape changed under future perturbation",
            }

        base_prefix = baseline_signal[: t_probe + 1]
        pert_prefix = perturbed_signal[: t_probe + 1]

        nan_mismatch = np.isnan(base_prefix) != np.isnan(pert_prefix)
        if np.any(nan_mismatch):
            bad_rows = np.where(np.any(nan_mismatch, axis=1))[0]
            first_violation_date = panel.dates[int(bad_rows[0])]
            return {
                "passed": False,
                "probes_checked": len(probes),
                "max_abs_diff": float("inf"),
                "first_violation_date": first_violation_date,
                "probe_date": panel.dates[t_probe],
                "reason": "LOOKAHEAD_BIAS_DETECTED: NaN mask changed when future bars were perturbed",
            }

        finite_mask = np.isfinite(base_prefix) & np.isfinite(pert_prefix)
        if np.any(finite_mask):
            diffs = np.abs(base_prefix - pert_prefix)
            diffs = np.where(finite_mask, diffs, 0.0)
            probe_max = float(np.max(diffs))
            worst_diff = max(worst_diff, probe_max)
            if probe_max > atol:
                bad_rows = np.where(np.max(diffs, axis=1) > atol)[0]
                first_violation_date = panel.dates[int(bad_rows[0])]
                return {
                    "passed": False,
                    "probes_checked": len(probes),
                    "max_abs_diff": probe_max,
                    "first_violation_date": first_violation_date,
                    "probe_date": panel.dates[t_probe],
                    "reason": (
                        f"LOOKAHEAD_BIAS_DETECTED: signal at {first_violation_date} changed by "
                        f"{probe_max:.3e} when bars after {panel.dates[t_probe]} were perturbed"
                    ),
                }

    return {
        "passed": True,
        "probes_checked": len(probes),
        "max_abs_diff": worst_diff,
        "first_violation_date": None,
        "reason": "CAUSALITY_VERIFIED",
    }
