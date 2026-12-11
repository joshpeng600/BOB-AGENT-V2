#!/usr/bin/env python3
"""Study 2: 2x2 Quantitative Attribution Study (Prediction Signal vs Portfolio/Risk Control).

Decomposes the OOS performance gain between the baseline (qexp_000: mom_20d + equal weight +
no smoothing) and the champion (qexp_007: 4-factor crash-protected Ridge + inv_vol risk-parity
+ EMA(10) + 0.35 rebalance buffer) on identical Walk-Forward OOS folds and 10 bps costs:

                     | P0: Old Portfolio (equal, EMA=1, buf=0) | P1: New Portfolio (inv_vol, EMA=10, buf=0.35)
  -------------------+-----------------------------------------+----------------------------------------------
  S0: Old Signal     | (S0, P0) Baseline (qexp_000)            | (S0, P1) Old Signal + New Risk/Cost Control
  S1: New Signal     | (S1, P0) New Ridge + Old Portfolio      | (S1, P1) Full Champion (qexp_007)

Computes exact main effects (Shapley-style average across both levels of the other factor)
and interaction synergy for Net Sharpe, Gross Sharpe, RankIC, Max Drawdown, and Turnover.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.quant.canary import run_lookahead_canary_audit
from src.quant.data import (
    generate_synthetic_market_panel,
    load_market_panel,
    walk_forward_fold_slices,
)
from src.quant.evaluator import evaluate_walk_forward
from src.quant.factors import build_strategy_signal
from src.quant.integrity import quant_run_commit, verify_quant_protected_files


SIGNALS: dict[str, dict[str, Any]] = {
    "S0_old_mom_20d": {
        "label": "Old Signal (20d Momentum)",
        "base_spec": {"kind": "single_factor", "factor": "mom_20d"},
    },
    "S1_new_ridge_4f": {
        "label": "New Signal (4-Factor Crash-Protected Ridge)",
        "base_spec": {
            "kind": "walk_forward_ridge",
            "factors": [
                "crash_protected_mom_12m",
                "mom_252d_skip21",
                "vol_scaled_mom_120d",
                "vol_price_confirm_20d",
            ],
            "ridge_alpha": 50.0,
            "horizon": 10,
        },
    },
}

PORTFOLIOS: dict[str, dict[str, Any]] = {
    "P0_old_equal_raw": {
        "label": "Old Portfolio (Equal-Weight, EMA=1, Buffer=0.0)",
        "overrides": {"ema_span": 1, "rebalance_buffer": 0.0, "weighting_mode": "equal"},
    },
    "P1_new_invvol_buffered": {
        "label": "New Portfolio (Inv-Vol Risk-Parity, EMA=10, Buffer=0.35)",
        "overrides": {"ema_span": 10, "rebalance_buffer": 0.35, "weighting_mode": "inv_vol"},
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def run_quant_attribution_2x2(
    repo_root: Path,
    *,
    data_dir: Path | None = None,
    synthetic: bool = False,
    synthetic_seed: int = 42,
    persist_outputs: bool = True,
) -> dict[str, Any]:
    """Execute the 2x2 factorial attribution study under identical Walk-Forward OOS folds."""
    t0 = time.monotonic()
    repo_root = repo_root.resolve()
    integrity = verify_quant_protected_files(repo_root)
    if not integrity["all_ok"]:
        raise RuntimeError(f"Quant protected files integrity check failed: {integrity}")

    contract = json.loads(
        (repo_root / "governance" / "quant_task_contract.json").read_text(encoding="utf-8")
    )
    if contract.get("test_access_allowed") is not False:
        raise ValueError("quant_task_contract must enforce test_access_allowed=false")

    if synthetic:
        panel = generate_synthetic_market_panel(n_days=1260, n_assets=16, seed=synthetic_seed)
        valid_start = panel.dates[int(panel.n_days * 0.70)]
        valid_end = panel.dates[-1]
        data_source = f"synthetic_market(seed={synthetic_seed})"
    else:
        target_dir = (data_dir or (repo_root / "data" / "quant")).resolve()
        panel = load_market_panel(
            target_dir,
            symbols=contract.get("universe"),
            max_date=str(contract["maximum_development_date"]),
            allow_test=False,
        )
        valid_start, valid_end = contract["splits"]["valid"]
        data_source = f"public_etf_ohlcv({target_dir.name}, {panel.n_assets} ETFs)"

    folds = walk_forward_fold_slices(
        panel.dates,
        valid_start=str(valid_start),
        valid_end=str(valid_end),
        n_folds=int(contract.get("walk_forward_folds", 3)),
    )
    cost_bps = float(contract.get("transaction_cost_bps", 10.0))
    top_q = float(contract.get("top_quantile", 0.25))
    market_neutral = bool(contract.get("market_neutral", True))
    probe_train_end = int(folds[0]["train_end_idx"])

    cells: dict[str, dict[str, Any]] = {}
    for sig_key, sig_info in SIGNALS.items():
        for port_key, port_info in PORTFOLIOS.items():
            cell_id = f"{sig_key[:2]}_{port_key[:2]}"
            spec = {**sig_info["base_spec"], **port_info["overrides"]}
            probe_indices = (
                [probe_train_end, int(folds[0]["eval_end_idx"]), int(folds[1]["eval_end_idx"])]
                if spec["kind"] == "walk_forward_ridge"
                else [max(65, int(probe_train_end * 0.60)), probe_train_end, int(folds[1]["eval_start_idx"])]
            )
            canary = run_lookahead_canary_audit(
                panel,
                lambda p, s=spec: build_strategy_signal(p, s, train_end_idx=probe_train_end)[0],
                probe_indices=probe_indices,
            )
            if not canary["passed"]:
                raise RuntimeError(f"Canary failed unexpectedly for {cell_id}: {canary}")
            wf = evaluate_walk_forward(
                panel,
                spec,
                folds,
                transaction_cost_bps=cost_bps,
                top_quantile=top_q,
                market_neutral=market_neutral,
                n_trials=4,
            )
            cells[cell_id] = {
                "cell_id": cell_id,
                "signal_key": sig_key,
                "signal_label": sig_info["label"],
                "portfolio_key": port_key,
                "portfolio_label": port_info["label"],
                "canary_passed": True,
                "net_sharpe": wf["net_sharpe"],
                "gross_sharpe": wf["gross_sharpe"],
                "deflated_sharpe_ratio": wf["deflated_sharpe_ratio"],
                "rank_ic": wf["rank_ic"],
                "icir": wf["icir"],
                "annual_return": wf["annual_return"],
                "annual_volatility": wf["annual_volatility"],
                "max_drawdown": wf["max_drawdown"],
                "market_beta": wf["market_beta"],
                "daily_turnover": wf["daily_turnover"],
                "per_fold": wf["per_fold"],
            }

    def _decompose(metric: str) -> dict[str, Any]:
        v00 = float(cells["S0_P0"][metric])
        v01 = float(cells["S0_P1"][metric])
        v10 = float(cells["S1_P0"][metric])
        v11 = float(cells["S1_P1"][metric])
        total = v11 - v00
        # Shapley / ANOVA main effects (exact additive decomposition: signal + portfolio = total)
        signal_main = 0.5 * ((v10 - v00) + (v11 - v01))
        portfolio_main = 0.5 * ((v01 - v00) + (v11 - v10))
        interaction = v11 - v10 - v01 + v00
        return {
            "S0_P0_baseline": round(v00, 6),
            "S0_P1_old_sig_new_port": round(v01, 6),
            "S1_P0_new_sig_old_port": round(v10, 6),
            "S1_P1_champion": round(v11, 6),
            "total_delta": round(total, 6),
            "signal_shapley_contribution": round(signal_main, 6),
            "portfolio_shapley_contribution": round(portfolio_main, 6),
            "signal_share_pct": round(100.0 * signal_main / total, 2) if abs(total) > 1e-9 else 0.0,
            "portfolio_share_pct": round(100.0 * portfolio_main / total, 2) if abs(total) > 1e-9 else 0.0,
            "interaction_synergy": round(interaction, 6),
            "pure_signal_at_old_port": round(v10 - v00, 6),
            "pure_signal_at_new_port": round(v11 - v01, 6),
            "pure_portfolio_at_old_sig": round(v01 - v00, 6),
            "pure_portfolio_at_new_sig": round(v11 - v10, 6),
        }

    attribution = {
        metric: _decompose(metric)
        for metric in ("net_sharpe", "gross_sharpe", "rank_ic", "max_drawdown", "daily_turnover")
    }

    report = {
        "schema_version": 1,
        "study": "quant_2x2_signal_vs_portfolio_attribution",
        "generated_at_utc": _utc_now(),
        "commit_sha": quant_run_commit(repo_root),
        "data_source": data_source,
        "data_hash": panel.data_hash,
        "maximum_development_date": panel.max_date_enforced,
        "transaction_cost_bps": cost_bps,
        "test_access": False,
        "protected_quant_files": integrity,
        "cells": cells,
        "attribution": attribution,
        "wall_time_seconds": round(time.monotonic() - t0, 4),
    }

    if persist_outputs:
        out_path = repo_root / "reports" / "quant_attribution_2x2.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 2x2 Signal vs Portfolio Quant Attribution Study.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--no-persist", action="store_true")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    report = run_quant_attribution_2x2(
        repo_root,
        data_dir=args.data_dir,
        synthetic=args.synthetic,
        persist_outputs=not args.no_persist,
    )
    print(f"=== Study 2: 2x2 Quant Signal vs Portfolio Attribution ({report['data_source']}) ===")
    for cid in ("S0_P0", "S0_P1", "S1_P0", "S1_P1"):
        c = report["cells"][cid]
        print(
            f"  {cid} | NetSharpe={c['net_sharpe']:+6.3f} | GrossSharpe={c['gross_sharpe']:+6.3f} | "
            f"RankIC={c['rank_ic']:+7.4f} | MDD={c['max_drawdown']*100:5.2f}% | "
            f"Turn={c['daily_turnover']*100:5.1f}% | {c['signal_label']} x {c['portfolio_label']}"
        )
    ns = report["attribution"]["net_sharpe"]
    gs = report["attribution"]["gross_sharpe"]
    ic = report["attribution"]["rank_ic"]
    mdd = report["attribution"]["max_drawdown"]
    print(
        f"Net Sharpe Decomposition (Total={ns['total_delta']:+.3f}): "
        f"Signal={ns['signal_shapley_contribution']:+.3f} ({ns['signal_share_pct']:.1f}%) | "
        f"Portfolio/Risk/Cost={ns['portfolio_shapley_contribution']:+.3f} ({ns['portfolio_share_pct']:.1f}%) | "
        f"Interaction={ns['interaction_synergy']:+.3f}"
    )
    print(
        f"Gross Sharpe (pre-cost, Total={gs['total_delta']:+.3f}): "
        f"Signal={gs['signal_shapley_contribution']:+.3f} ({gs['signal_share_pct']:.1f}%) | "
        f"Portfolio={gs['portfolio_shapley_contribution']:+.3f} ({gs['portfolio_share_pct']:.1f}%)"
    )
    print(
        f"RankIC (pure ranking, Total={ic['total_delta']:+.4f}): "
        f"Signal={ic['signal_shapley_contribution']:+.4f} ({ic['signal_share_pct']:.1f}%) | "
        f"Portfolio={ic['portfolio_shapley_contribution']:+.4f} ({ic['portfolio_share_pct']:.1f}%)"
    )
    print(
        f"Max Drawdown (Total={mdd['total_delta']*100:+.2f}pp): "
        f"Signal={mdd['signal_shapley_contribution']*100:+.2f}pp | "
        f"Portfolio={mdd['portfolio_shapley_contribution']*100:+.2f}pp"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
