#!/usr/bin/env python3
"""BOB-Quant Autonomous Multi-Iteration Research Loop (0 manual interventions).

Supports dual-mode research planning:
  - ``--planner rule`` (default): deterministic, offline-reproducible 8-iteration campaign.
  - ``--planner llm --agent-backend <claude|codex|gemini|http_api>``: live LLM Strategist
    proposing dynamic JSON hypotheses from Train-Only EDA & prior OOS reflections, with
    schema repair retries and real token telemetry.

Every run enforces:
  1. SHA-256 integrity of src/quant/evaluator.py and src/quant/canary.py.
  2. Strict maximum_development_date truncation (test_access=false, valid-only).
  3. Role E Automated Look-Ahead Bias Canary Audit (future-perturbation test).
  4. Role E Protected Walk-Forward 3-Fold T+1 Evaluation (10 bps cost, DSR, Market Beta).
  5. Role A Fail-Closed Promotion Gate (Sharpe delta, RankIC, MDD, Turnover, Fold consistency).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.quant.canary import run_lookahead_canary_audit
from src.quant.data import (
    MarketPanel,
    generate_synthetic_market_panel,
    load_market_panel,
    walk_forward_fold_slices,
)
from src.quant.evaluator import evaluate_quant_gate, evaluate_walk_forward
from src.quant.factors import build_strategy_signal
from src.quant.integrity import verify_quant_protected_files
from src.quant.planner import LLMQuantStrategist


DEFAULT_RESEARCH_PLAN: tuple[dict[str, Any], ...] = (
    {
        "experiment_id": "qexp_000",
        "is_baseline": True,
        "name": "baseline_mom_20d",
        "single_change": "baseline: 20-day cross-sectional momentum (T+1, equal-weight, 10bps cost)",
        "hypothesis": "Establish reproducible T+1 cross-sectional momentum baseline across 3 Walk-Forward OOS folds.",
        "strategy": {"kind": "single_factor", "factor": "mom_20d", "ema_span": 1, "rebalance_buffer": 0.0, "weighting_mode": "equal"},
    },
    {
        "experiment_id": "qexp_001",
        "name": "short_term_reversal_5d",
        "single_change": "factor: mom_20d -> rev_5d (short-horizon liquidity mean-reversion)",
        "hypothesis": "Train-only EDA shows positive 5d reversal RankIC; test whether raw mean-reversion survives 10 bps transaction costs.",
        "strategy": {"kind": "single_factor", "factor": "rev_5d", "ema_span": 1, "rebalance_buffer": 0.0, "weighting_mode": "equal"},
    },
    {
        "experiment_id": "qexp_002",
        "name": "jegadeesh_titman_12m_skip1m",
        "single_change": "horizon: 20d -> 252d-skip-21d classic 12m-1m cross-asset momentum",
        "hypothesis": "Train-only EDA confirms short-term reversal noise; classic 12m-skip-1m momentum aligns with macro cross-asset trends while cutting turnover.",
        "strategy": {"kind": "single_factor", "factor": "mom_252d_skip21", "ema_span": 1, "rebalance_buffer": 0.0, "weighting_mode": "equal"},
    },
    {
        "experiment_id": "qexp_003",
        "name": "canary_negative_control_leaky",
        "single_change": "negative control: deliberately leaky t+1 signal to verify Role E Canary",
        "hypothesis": "Verify that Role E's future-perturbation Canary automatically detects look-ahead bias, rejects the candidate fail-closed, and recovers cleanly.",
        "strategy": {"kind": "single_factor", "factor": "leaky_future_return", "ema_span": 1, "rebalance_buffer": 0.0, "weighting_mode": "equal"},
    },
    {
        "experiment_id": "qexp_004",
        "name": "vol_scaled_120d_trend",
        "single_change": "factor: add risk-adjusted 120d volatility-scaled momentum (60d vol)",
        "hypothesis": "Scaling 6-month trend by 60-day realized volatility equalizes cross-asset risk across equities, bonds, and commodities.",
        "strategy": {"kind": "single_factor", "factor": "vol_scaled_mom_120d", "ema_span": 1, "rebalance_buffer": 0.0, "weighting_mode": "equal"},
    },
    {
        "experiment_id": "qexp_005",
        "name": "walk_forward_ridge_multifactor",
        "single_change": "model: Walk-Forward L2 Ridge combiner over 4 orthogonal causal factors (EMA=10, buffer=0.35)",
        "hypothesis": "Combining 12m-1m momentum, 120d vol-scaled momentum, 120d raw momentum, and volume-price confirmation via strictly in-sample Ridge with turnover buffering improves OOS Net Sharpe.",
        "strategy": {
            "kind": "walk_forward_ridge",
            "factors": [
                "mom_252d_skip21",
                "vol_scaled_mom_120d",
                "mom_120d",
                "vol_price_confirm_20d",
            ],
            "ridge_alpha": 50.0,
            "horizon": 10,
            "ema_span": 10,
            "rebalance_buffer": 0.35,
            "weighting_mode": "equal",
        },
    },
    {
        "experiment_id": "qexp_006",
        "name": "turnover_buffered_12m_skip1m",
        "single_change": "execution: add causal EMA(span=10) + 0.35 rebalance buffer to 12m-1m momentum",
        "hypothesis": "Directly reducing daily portfolio churn via causal EMA smoothing and buffered rebalancing preserves 12m-1m RankIC while slashing 10 bps transaction cost drag.",
        "strategy": {
            "kind": "single_factor",
            "factor": "mom_252d_skip21",
            "ema_span": 10,
            "rebalance_buffer": 0.35,
            "weighting_mode": "equal",
        },
    },
    {
        "experiment_id": "qexp_007",
        "name": "inv_vol_crash_protected_ridge",
        "single_change": "portfolio+regime: switch to causal inverse-volatility risk-parity weighting + Daniel-Moskowitz crash-protected 12m momentum",
        "hypothesis": "Replacing equal weights with causal trailing-20d inverse-volatility weighting and adding crash-protected 12m momentum mitigates Fold 1 bear-to-bull momentum crashes and improves OOS Sharpe and DSR.",
        "strategy": {
            "kind": "walk_forward_ridge",
            "factors": [
                "crash_protected_mom_12m",
                "mom_252d_skip21",
                "vol_scaled_mom_120d",
                "vol_price_confirm_20d",
            ],
            "ridge_alpha": 50.0,
            "horizon": 10,
            "ema_span": 10,
            "rebalance_buffer": 0.35,
            "weighting_mode": "inv_vol",
        },
    },
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _git_head(repo_root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        sha = res.stdout.strip()
        if len(sha) == 40:
            return sha
    except (OSError, subprocess.CalledProcessError):
        pass
    return "0" * 40


def run_train_eda(panel: MarketPanel, train_end_idx: int) -> dict[str, Any]:
    """Automated train-split-only exploratory data analysis (never reads valid or test bars)."""
    sub_close = panel.close[: train_end_idx + 1]
    rets = sub_close[1:] / np.maximum(sub_close[:-1], 1e-12) - 1.0
    ann_vols = np.std(rets, axis=0, ddof=1) * np.sqrt(252.0)
    cs_dispersion = np.std(rets, axis=1)
    ac1 = []
    for j in range(rets.shape[1]):
        r = rets[:, j]
        if len(r) > 20 and np.std(r[:-1]) > 1e-12 and np.std(r[1:]) > 1e-12:
            ac1.append(float(np.corrcoef(r[:-1], r[1:])[0, 1]))
    return {
        "train_start_date": panel.dates[0],
        "train_end_date": panel.dates[train_end_idx],
        "train_days": train_end_idx + 1,
        "n_assets": panel.n_assets,
        "median_ann_volatility": round(float(np.median(ann_vols)), 4),
        "max_ann_volatility": round(float(np.max(ann_vols)), 4),
        "mean_daily_cross_sectional_dispersion": round(float(np.mean(cs_dispersion)), 5),
        "mean_lag1_autocorrelation": round(float(np.mean(ac1)) if ac1 else 0.0, 5),
        "test_access": False,
    }


def _build_reflection(
    exp_id: str,
    decision: str,
    metrics: Mapping[str, Any] | None,
    canary: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> str:
    if decision == "BASELINE":
        assert metrics is not None
        return (
            f"Baseline established: OOS net_sharpe={metrics['net_sharpe']:.3f}, "
            f"DSR={metrics['deflated_sharpe_ratio']:.3f}, rank_ic={metrics['rank_ic']:.4f}, "
            f"beta={metrics['market_beta']:+.3f}, turnover={metrics['daily_turnover']*100:.1f}%/day."
        )
    if decision == "REJECT_LOOKAHEAD":
        return (
            f"Canary caught look-ahead bias ({canary.get('reason')}). "
            "Candidate rejected fail-closed without polluting champion; resuming with causal hypotheses."
        )
    assert metrics is not None
    if decision == "KEEP":
        return (
            f"Promoted {exp_id}: OOS net_sharpe={metrics['net_sharpe']:.3f} "
            f"(delta={gate['net_sharpe_delta']:+.3f}, DSR={metrics['deflated_sharpe_ratio']:.3f}), "
            f"rank_ic={metrics['rank_ic']:.4f}, beta={metrics['market_beta']:+.3f}, "
            f"mdd={metrics['max_drawdown']:.3f}, turnover={metrics['daily_turnover']:.3f}."
        )
    return (
        f"Rejected {exp_id} ({gate['reason']}): OOS net_sharpe={metrics['net_sharpe']:.3f} "
        f"(delta={gate['net_sharpe_delta']:+.3f}, DSR={metrics['deflated_sharpe_ratio']:.3f}), "
        f"turnover={metrics['daily_turnover']:.3f}. Retaining previous champion."
    )


def run_quant_campaign(
    repo_root: Path,
    *,
    data_dir: Path | None = None,
    synthetic: bool = False,
    synthetic_seed: int = 42,
    persist_outputs: bool = True,
    plan: Sequence[Mapping[str, Any]] = DEFAULT_RESEARCH_PLAN,
    planner_mode: str = "rule",
    agent_backend: str = "http_api",
    max_iterations: int | None = None,
    strategist: LLMQuantStrategist | None = None,
) -> dict[str, Any]:
    """Execute a complete 0-manual-intervention autonomous quant research campaign."""
    t_campaign = time.monotonic()
    repo_root = repo_root.resolve()
    if planner_mode not in {"rule", "llm"}:
        raise ValueError(f"unsupported planner_mode {planner_mode!r}; expected 'rule' or 'llm'")

    # 1. Fail-closed verification of Quant's protected evaluator & canary SHA-256 hashes
    quant_integrity = verify_quant_protected_files(repo_root)
    if not quant_integrity["all_ok"]:
        raise RuntimeError(
            f"Quant protected evaluator/canary integrity check failed: {quant_integrity}"
        )

    contract = json.loads(
        (repo_root / "governance" / "quant_task_contract.json").read_text(encoding="utf-8")
    )
    if contract.get("test_access_allowed") is not False or contract.get("evaluation_split") != "valid":
        raise ValueError("quant_task_contract must enforce test_access_allowed=false and evaluation_split='valid'")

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
    eda = run_train_eda(panel, train_end_idx=int(folds[0]["train_end_idx"]))
    cost_bps = float(contract.get("transaction_cost_bps", 10.0))
    top_q = float(contract.get("top_quantile", 0.25))
    market_neutral = bool(contract.get("market_neutral", True))
    gate_cfg = dict(contract.get("acceptance_gate", {}))
    head_sha = _git_head(repo_root)

    active_strategist = strategist
    if planner_mode == "llm" and active_strategist is None:
        active_strategist = LLMQuantStrategist(backend_name=agent_backend, repo_root=repo_root)

    if planner_mode == "llm":
        total_steps = max(2, int(max_iterations or 5))
    else:
        total_steps = len(plan) if max_iterations is None else min(len(plan), max(1, int(max_iterations)))

    records: list[dict[str, Any]] = []
    baseline_eval: dict[str, Any] | None = None
    champion_eval: dict[str, Any] | None = None
    champion_id: str | None = None
    champion_name: str | None = None
    canary_blocked_count = 0
    total_llm_tokens = 0
    scored_trial_count = 0

    for step_idx in range(total_steps):
        t_iter = time.monotonic()
        planner_telemetry: dict[str, Any] = {
            "planner_mode": planner_mode,
            "llm_backend": agent_backend if planner_mode == "llm" else None,
            "total_tokens": 0,
            "attempts": 1,
            "recovery_events": [],
        }
        if planner_mode == "llm" and step_idx > 0:
            assert active_strategist is not None
            exp_id = f"qexp_{step_idx:03d}"
            item, planner_telemetry = active_strategist.propose(
                eda=eda,
                history=records,
                experiment_id=exp_id,
            )
            total_llm_tokens += int(planner_telemetry.get("total_tokens", 0))
        else:
            item = dict(plan[step_idx])
            exp_id = str(item["experiment_id"])

        name = str(item["name"])
        strategy_spec = dict(item["strategy"])
        is_baseline = bool(item.get("is_baseline", step_idx == 0))

        # Role E: Automated Look-Ahead Bias Canary Audit
        probe_train_end = int(folds[0]["train_end_idx"])

        def _signal_only(p: MarketPanel) -> np.ndarray:
            sig, _meta = build_strategy_signal(p, strategy_spec, train_end_idx=probe_train_end)
            return sig

        if strategy_spec.get("kind") == "walk_forward_ridge":
            probe_indices = [
                probe_train_end,
                int(folds[0]["eval_end_idx"]),
                int(folds[1]["eval_end_idx"]),
            ]
        else:
            probe_indices = [
                max(65, int(probe_train_end * 0.60)),
                probe_train_end,
                int(folds[1]["eval_start_idx"]),
            ]

        canary = run_lookahead_canary_audit(
            panel,
            _signal_only,
            probe_indices=probe_indices,
        )

        if not canary["passed"]:
            canary_blocked_count += 1
            wall_s = round(time.monotonic() - t_iter, 4)
            gate = {
                "decision": "REJECT_LOOKAHEAD",
                "reason": canary["reason"],
                "net_sharpe_delta": None,
                "positive_folds": 0,
                "total_folds": len(folds),
                "checks": {"canary_pass": False},
            }
            reflection = _build_reflection(exp_id, "REJECT_LOOKAHEAD", None, canary, gate)
            records.append(
                {
                    "schema_version": 2,
                    "experiment_id": exp_id,
                    "name": name,
                    "commit_sha": head_sha,
                    "data_hash": panel.data_hash,
                    "hypothesis": str(item["hypothesis"]),
                    "single_change": str(item["single_change"]),
                    "reasoning": str(item.get("reasoning", "")),
                    "strategy": strategy_spec,
                    "planner": planner_telemetry,
                    "canary_audit": canary,
                    "decision": "REJECT_LOOKAHEAD",
                    "gate": gate,
                    "metrics": None,
                    "reflection": reflection,
                    "wall_time_seconds": wall_s,
                    "manual_interventions": 0,
                    "test_access": False,
                    "recorded_at_utc": _utc_now(),
                }
            )
            continue

        # Role E: Protected Walk-Forward T+1 Evaluation (passing cumulative trial count for DSR)
        scored_trial_count += 1
        wf_eval = evaluate_walk_forward(
            panel,
            strategy_spec,
            folds,
            transaction_cost_bps=cost_bps,
            top_quantile=top_q,
            market_neutral=market_neutral,
            n_trials=scored_trial_count,
        )
        metrics_summary = {
            k: wf_eval[k]
            for k in (
                "net_sharpe",
                "net_sharpe_std",
                "gross_sharpe",
                "deflated_sharpe_ratio",
                "rank_ic",
                "icir",
                "annual_return",
                "annual_volatility",
                "total_return",
                "max_drawdown",
                "calmar",
                "win_rate",
                "market_beta",
                "daily_turnover",
                "weighting_mode",
                "n_folds",
            )
        }

        if is_baseline or champion_eval is None:
            decision = "BASELINE"
            gate = {
                "decision": "BASELINE",
                "reason": "official reference baseline established",
                "net_sharpe_delta": 0.0,
                "positive_folds": len(folds),
                "total_folds": len(folds),
                "checks": {"canary_pass": True},
            }
            baseline_eval = wf_eval
            champion_eval = wf_eval
            champion_id = exp_id
            champion_name = name
        else:
            gate = evaluate_quant_gate(champion_eval, wf_eval, canary, gate_cfg)
            decision = gate["decision"]
            if decision == "KEEP":
                champion_eval = wf_eval
                champion_id = exp_id
                champion_name = name

        wall_s = round(time.monotonic() - t_iter, 4)
        reflection = _build_reflection(exp_id, decision, metrics_summary, canary, gate)
        records.append(
            {
                "schema_version": 2,
                "experiment_id": exp_id,
                "name": name,
                "commit_sha": head_sha,
                "data_hash": panel.data_hash,
                "hypothesis": str(item["hypothesis"]),
                "single_change": str(item["single_change"]),
                "reasoning": str(item.get("reasoning", "")),
                "strategy": strategy_spec,
                "planner": planner_telemetry,
                "canary_audit": canary,
                "decision": decision,
                "gate": gate,
                "metrics": metrics_summary,
                "per_fold": wf_eval["per_fold"],
                "reflection": reflection,
                "wall_time_seconds": wall_s,
                "manual_interventions": 0,
                "test_access": False,
                "recorded_at_utc": _utc_now(),
            }
        )

    assert baseline_eval is not None and champion_eval is not None and champion_id is not None
    total_wall = round(time.monotonic() - t_campaign, 4)
    summary = {
        "schema_version": 2,
        "task_id": contract["task_id"],
        "display_name": contract["display_name"],
        "generated_at_utc": _utc_now(),
        "commit_sha": head_sha,
        "planner_mode": planner_mode,
        "llm_backend": agent_backend if planner_mode == "llm" else None,
        "total_llm_tokens": total_llm_tokens,
        "protected_quant_files": quant_integrity,
        "data_source": data_source,
        "data_hash": panel.data_hash,
        "universe": list(panel.symbols),
        "n_assets": panel.n_assets,
        "maximum_development_date": panel.max_date_enforced,
        "transaction_cost_bps": cost_bps,
        "execution_lag_days": int(contract.get("execution_lag_days", 1)),
        "test_access": False,
        "manual_interventions": 0,
        "total_iterations": len(records),
        "canary_blocked_count": canary_blocked_count,
        "total_wall_time_seconds": total_wall,
        "eda": eda,
        "folds": [
            {
                "fold": f["fold"],
                "train_end_date": f["train_end_date"],
                "eval_start_date": f["eval_start_date"],
                "eval_end_date": f["eval_end_date"],
                "eval_days": f["eval_days"],
            }
            for f in folds
        ],
        "baseline": {
            "experiment_id": records[0]["experiment_id"],
            "name": records[0]["name"],
            "net_sharpe": baseline_eval["net_sharpe"],
            "deflated_sharpe_ratio": baseline_eval["deflated_sharpe_ratio"],
            "rank_ic": baseline_eval["rank_ic"],
            "icir": baseline_eval["icir"],
            "annual_return": baseline_eval["annual_return"],
            "annual_volatility": baseline_eval["annual_volatility"],
            "total_return": baseline_eval["total_return"],
            "max_drawdown": baseline_eval["max_drawdown"],
            "win_rate": baseline_eval["win_rate"],
            "market_beta": baseline_eval["market_beta"],
            "daily_turnover": baseline_eval["daily_turnover"],
            "weighting_mode": baseline_eval["weighting_mode"],
            "per_fold": baseline_eval["per_fold"],
            "equity_curve": baseline_eval["equity_curve"],
        },
        "champion": {
            "experiment_id": champion_id,
            "name": champion_name,
            "net_sharpe": champion_eval["net_sharpe"],
            "net_sharpe_vs_baseline": round(
                champion_eval["net_sharpe"] - baseline_eval["net_sharpe"], 6
            ),
            "deflated_sharpe_ratio": champion_eval["deflated_sharpe_ratio"],
            "rank_ic": champion_eval["rank_ic"],
            "icir": champion_eval["icir"],
            "annual_return": champion_eval["annual_return"],
            "annual_volatility": champion_eval["annual_volatility"],
            "total_return": champion_eval["total_return"],
            "max_drawdown": champion_eval["max_drawdown"],
            "win_rate": champion_eval["win_rate"],
            "market_beta": champion_eval["market_beta"],
            "daily_turnover": champion_eval["daily_turnover"],
            "weighting_mode": champion_eval["weighting_mode"],
            "per_fold": champion_eval["per_fold"],
            "equity_curve": champion_eval["equity_curve"],
        },
        "experiments": [
            {
                "experiment_id": r["experiment_id"],
                "name": r["name"],
                "decision": r["decision"],
                "single_change": r["single_change"],
                "hypothesis": r["hypothesis"],
                "planner_mode": r["planner"]["planner_mode"],
                "tokens": r["planner"]["total_tokens"],
                "canary_passed": bool(r["canary_audit"]["passed"]),
                "canary_reason": r["canary_audit"]["reason"],
                "net_sharpe": r["metrics"]["net_sharpe"] if r["metrics"] else None,
                "deflated_sharpe_ratio": r["metrics"]["deflated_sharpe_ratio"] if r["metrics"] else None,
                "net_sharpe_delta": r["gate"]["net_sharpe_delta"],
                "rank_ic": r["metrics"]["rank_ic"] if r["metrics"] else None,
                "icir": r["metrics"]["icir"] if r["metrics"] else None,
                "annual_return": r["metrics"]["annual_return"] if r["metrics"] else None,
                "max_drawdown": r["metrics"]["max_drawdown"] if r["metrics"] else None,
                "market_beta": r["metrics"]["market_beta"] if r["metrics"] else None,
                "daily_turnover": r["metrics"]["daily_turnover"] if r["metrics"] else None,
                "weighting_mode": r["metrics"]["weighting_mode"] if r["metrics"] else None,
                "positive_folds": r["gate"]["positive_folds"],
                "total_folds": r["gate"]["total_folds"],
                "wall_time_seconds": r["wall_time_seconds"],
                "reflection": r["reflection"],
            }
            for r in records
        ],
    }

    if persist_outputs:
        hist_path = repo_root / "coordination" / "quant_history.jsonl"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        hist_path.write_text(
            "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records) + "\n",
            encoding="utf-8",
        )

        csv_path = repo_root / "reports" / "quant_experiments.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "experiment_id",
            "name",
            "decision",
            "canary_passed",
            "net_sharpe",
            "deflated_sharpe_ratio",
            "net_sharpe_delta",
            "rank_ic",
            "icir",
            "annual_return",
            "max_drawdown",
            "market_beta",
            "daily_turnover",
            "weighting_mode",
            "tokens",
            "wall_time_seconds",
            "manual_interventions",
            "single_change",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            for row in summary["experiments"]:
                writer.writerow(
                    {
                        "experiment_id": row["experiment_id"],
                        "name": row["name"],
                        "decision": row["decision"],
                        "canary_passed": row["canary_passed"],
                        "net_sharpe": "" if row["net_sharpe"] is None else row["net_sharpe"],
                        "deflated_sharpe_ratio": "" if row["deflated_sharpe_ratio"] is None else row["deflated_sharpe_ratio"],
                        "net_sharpe_delta": "" if row["net_sharpe_delta"] is None else row["net_sharpe_delta"],
                        "rank_ic": "" if row["rank_ic"] is None else row["rank_ic"],
                        "icir": "" if row["icir"] is None else row["icir"],
                        "annual_return": "" if row["annual_return"] is None else row["annual_return"],
                        "max_drawdown": "" if row["max_drawdown"] is None else row["max_drawdown"],
                        "market_beta": "" if row["market_beta"] is None else row["market_beta"],
                        "daily_turnover": "" if row["daily_turnover"] is None else row["daily_turnover"],
                        "weighting_mode": "" if row["weighting_mode"] is None else row["weighting_mode"],
                        "tokens": row["tokens"],
                        "wall_time_seconds": row["wall_time_seconds"],
                        "manual_interventions": 0,
                        "single_change": row["single_change"],
                    }
                )

        summary_path = repo_root / "reports" / "quant_campaign_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run BOB-Quant autonomous research loop.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory holding ETF OHLCV CSVs (default: data/quant)")
    parser.add_argument("--synthetic", action="store_true", help="Use offline synthetic multi-regime market panel")
    parser.add_argument("--seed", type=int, default=42, help="Synthetic market random seed")
    parser.add_argument("--planner", choices=("rule", "llm"), default="rule", help="Research planner mode (rule or llm)")
    parser.add_argument("--agent-backend", default="http_api", help="AgentBackend name when --planner llm")
    parser.add_argument("--max-iterations", type=int, default=None, help="Maximum campaign iterations")
    parser.add_argument("--no-persist", action="store_true", help="Run without writing reports/coordination files")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    try:
        summary = run_quant_campaign(
            repo_root,
            data_dir=args.data_dir,
            synthetic=args.synthetic,
            synthetic_seed=args.seed,
            persist_outputs=not args.no_persist,
            planner_mode=args.planner,
            agent_backend=args.agent_backend,
            max_iterations=args.max_iterations,
        )
    except Exception as exc:
        print(f"QUANT_CAMPAIGN=BLOCKED\nERROR={exc}\ntest_access=false", file=sys.stderr)
        return 2
    print(f"=== BOB-Quant Campaign Complete ({summary['data_source']}, planner={summary['planner_mode']}) ===")
    print(
        f"Protected Quant Files: {'PASS' if summary['protected_quant_files']['all_ok'] else 'FAIL'} "
        f"({summary['protected_quant_files']['verified_count']}/{summary['protected_quant_files']['total_count']})"
    )
    print(
        f"Baseline ({summary['baseline']['experiment_id']} {summary['baseline']['name']}): "
        f"Net Sharpe={summary['baseline']['net_sharpe']:.3f}, DSR={summary['baseline']['deflated_sharpe_ratio']:.3f}, "
        f"RankIC={summary['baseline']['rank_ic']:.4f}, Beta={summary['baseline']['market_beta']:+.3f}, "
        f"MDD={summary['baseline']['max_drawdown']*100:.2f}%, Turnover={summary['baseline']['daily_turnover']*100:.1f}%/day"
    )
    print(
        f"Champion ({summary['champion']['experiment_id']} {summary['champion']['name']}): "
        f"Net Sharpe={summary['champion']['net_sharpe']:.3f} (Delta={summary['champion']['net_sharpe_vs_baseline']:+.3f}), "
        f"DSR={summary['champion']['deflated_sharpe_ratio']:.3f}, "
        f"RankIC={summary['champion']['rank_ic']:.4f}, Beta={summary['champion']['market_beta']:+.3f}, "
        f"MDD={summary['champion']['max_drawdown']*100:.2f}%, Turnover={summary['champion']['daily_turnover']*100:.1f}%/day"
    )
    print(
        f"Canary Blocked={summary['canary_blocked_count']}, Manual Interventions={summary['manual_interventions']}, "
        f"Tokens={summary['total_llm_tokens']}, Test Access={summary['test_access']}, Wall={summary['total_wall_time_seconds']:.2f}s"
    )
    for exp in summary["experiments"]:
        sharpe_str = "BLOCKED" if exp["net_sharpe"] is None else f"{exp['net_sharpe']:+.3f}"
        dsr_str = "n/a" if exp["deflated_sharpe_ratio"] is None else f"{exp['deflated_sharpe_ratio']:.3f}"
        ic_str = "n/a" if exp["rank_ic"] is None else f"{exp['rank_ic']:+.4f}"
        beta_str = "n/a" if exp["market_beta"] is None else f"{exp['market_beta']:+.2f}"
        turn_str = "n/a" if exp["daily_turnover"] is None else f"{exp['daily_turnover']*100:.1f}%"
        print(
            f"  {exp['experiment_id']} | {exp['decision']:16s} | Canary={'PASS' if exp['canary_passed'] else 'FAIL'} | "
            f"Sharpe={sharpe_str:>7s} | DSR={dsr_str:>5s} | IC={ic_str:>7s} | Beta={beta_str:>5s} | Turn={turn_str:>6s} | {exp['name']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
