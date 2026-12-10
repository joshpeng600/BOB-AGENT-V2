#!/usr/bin/env python3
"""Study 3: 3-Arm Agent Marginal Value Benchmark (Rule-Fixed vs LLM-OneShot vs LLM-Adaptive).

Directly measures what the closed-loop autonomous Agent contributes to research outcomes
under identical initial Train-Only EDA, identical experiment budget (default 8 steps =
1 baseline + 7 proposals), and a strictly UNSEEN Outer Blind Evaluation Window scored ONCE
at the end of each arm's campaign (while keeping the official 2024-07..2025-12 holdout test
100% locked with test_access=false):

  Nested Temporal Split (all strictly <= maximum_development_date 2024-06-30):
    - Inner Train (EDA & model fitting)   : 2018-01-01 .. 2021-12-31
    - Inner Valid (2 Walk-Forward folds)  : 2022-01-01 .. 2023-06-30  [visible during search]
    - Outer Blind OOS (2 folds, 12 mos)   : 2023-07-01 .. 2024-06-30  [UNSEEN during search!]

  Three Controlled Arms (identical budget = N experiments):
    - Arm 1 (rule_fixed)   : Pre-written deterministic research plan (DEFAULT_RESEARCH_PLAN).
    - Arm 2 (llm_oneshot)  : Same LLM writes ALL proposals upfront at step 0 without feedback.
    - Arm 3 (llm_adaptive) : Same LLM sees each iteration's inner-valid metrics, Canary status,
                             and reflection before proposing the next iteration.

  Causal Contrasts on Outer Blind Window:
    - (LLM-OneShot  - Rule-Fixed)   : LLM prior domain knowledge without feedback.
    - (LLM-Adaptive - LLM-OneShot)  : PURE marginal value of closed-loop evidence-driven reflection.
    - (LLM-Adaptive - Rule-Fixed)   : End-to-end gain of autonomous closed-loop agent over fixed rules.
"""
from __future__ import annotations

import argparse
import json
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
from src.quant.planner import LLMOneShotPlanner, LLMQuantStrategist
from tools.quant_research_loop import DEFAULT_RESEARCH_PLAN, _build_reflection, run_train_eda


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _evaluate_candidate_on_folds(
    panel: MarketPanel,
    strategy_spec: Mapping[str, Any],
    folds: Sequence[Mapping[str, Any]],
    *,
    cost_bps: float,
    top_q: float,
    market_neutral: bool,
    n_trials: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    probe_train_end = int(folds[0]["train_end_idx"])
    probe_indices = (
        [probe_train_end, int(folds[0]["eval_end_idx"])]
        if strategy_spec.get("kind") == "walk_forward_ridge"
        else [max(65, int(probe_train_end * 0.60)), probe_train_end]
    )
    canary = run_lookahead_canary_audit(
        panel,
        lambda p: build_strategy_signal(p, strategy_spec, train_end_idx=probe_train_end)[0],
        probe_indices=probe_indices,
    )
    if not canary["passed"]:
        return canary, None
    wf = evaluate_walk_forward(
        panel,
        strategy_spec,
        folds,
        transaction_cost_bps=cost_bps,
        top_quantile=top_q,
        market_neutral=market_neutral,
        n_trials=n_trials,
    )
    return canary, wf


def _run_arm_search(
    *,
    arm_name: str,
    panel: MarketPanel,
    inner_folds: Sequence[Mapping[str, Any]],
    outer_blind_folds: Sequence[Mapping[str, Any]],
    eda: Mapping[str, Any],
    gate_cfg: Mapping[str, Any],
    cost_bps: float,
    top_q: float,
    market_neutral: bool,
    budget: int,
    oneshot_planner: LLMOneShotPlanner | None = None,
    adaptive_planner: LLMQuantStrategist | None = None,
) -> dict[str, Any]:
    """Run one arm for exactly ``budget`` steps on inner_folds, then score champion ONCE on outer_blind_folds."""
    t0 = time.monotonic()
    # Step 0: Identical baseline across all 3 arms
    baseline_item = dict(DEFAULT_RESEARCH_PLAN[0])
    base_canary, base_wf = _evaluate_candidate_on_folds(
        panel,
        baseline_item["strategy"],
        inner_folds,
        cost_bps=cost_bps,
        top_q=top_q,
        market_neutral=market_neutral,
        n_trials=1,
    )
    assert base_wf is not None
    baseline_record = {
        "experiment_id": baseline_item["experiment_id"],
        "name": baseline_item["name"],
        "strategy": baseline_item["strategy"],
        "canary_audit": base_canary,
        "decision": "BASELINE",
        "metrics": {
            k: base_wf[k]
            for k in ("net_sharpe", "deflated_sharpe_ratio", "rank_ic", "max_drawdown", "daily_turnover", "market_beta")
        },
        "reflection": _build_reflection(
            baseline_item["experiment_id"],
            "BASELINE",
            base_wf,
            base_canary,
            {"net_sharpe_delta": 0.0},
        ),
    }

    records: list[dict[str, Any]] = [baseline_record]
    champion_item: dict[str, Any] = baseline_item
    champion_inner_wf: dict[str, Any] = base_wf
    total_tokens = 0
    scored_trials = 1

    # Prepare upfront plan for rule_fixed or llm_oneshot
    preplanned: list[dict[str, Any]] = []
    if arm_name == "rule_fixed":
        preplanned = [dict(x) for x in DEFAULT_RESEARCH_PLAN[1:budget]]
    elif arm_name == "llm_oneshot":
        assert oneshot_planner is not None
        preplanned, tel = oneshot_planner.propose_plan(
            eda=eda,
            baseline_record=baseline_record,
            n_proposals=max(1, budget - 1),
        )
        total_tokens += int(tel.get("total_tokens", 0))

    for step_idx in range(1, budget):
        exp_id = f"qexp_{step_idx:03d}"
        if arm_name == "llm_adaptive":
            assert adaptive_planner is not None
            item, tel = adaptive_planner.propose(
                eda=eda,
                history=records,
                experiment_id=exp_id,
            )
            total_tokens += int(tel.get("total_tokens", 0))
        else:
            if step_idx - 1 >= len(preplanned):
                break
            item = dict(preplanned[step_idx - 1])
            item["experiment_id"] = exp_id

        canary, wf = _evaluate_candidate_on_folds(
            panel,
            item["strategy"],
            inner_folds,
            cost_bps=cost_bps,
            top_q=top_q,
            market_neutral=market_neutral,
            n_trials=scored_trials + 1,
        )
        if not canary["passed"] or wf is None:
            gate = {"decision": "REJECT_LOOKAHEAD", "reason": canary["reason"], "net_sharpe_delta": None}
            rec = {
                "experiment_id": exp_id,
                "name": item["name"],
                "strategy": item["strategy"],
                "canary_audit": canary,
                "decision": "REJECT_LOOKAHEAD",
                "metrics": None,
                "reflection": _build_reflection(exp_id, "REJECT_LOOKAHEAD", None, canary, gate),
            }
            records.append(rec)
            continue

        scored_trials += 1
        gate = evaluate_quant_gate(champion_inner_wf, wf, canary, gate_cfg)
        decision = gate["decision"]
        if decision == "KEEP":
            champion_item = item
            champion_inner_wf = wf
        rec = {
            "experiment_id": exp_id,
            "name": item["name"],
            "strategy": item["strategy"],
            "canary_audit": canary,
            "decision": decision,
            "metrics": {
                k: wf[k]
                for k in ("net_sharpe", "deflated_sharpe_ratio", "rank_ic", "max_drawdown", "daily_turnover", "market_beta")
            },
            "reflection": _build_reflection(exp_id, decision, wf, canary, gate),
        }
        records.append(rec)

    # FINAL UNSEEN EVALUATION: Score the arm's selected champion ONCE on Outer Blind Window!
    outer_canary, outer_wf = _evaluate_candidate_on_folds(
        panel,
        champion_item["strategy"],
        outer_blind_folds,
        cost_bps=cost_bps,
        top_q=top_q,
        market_neutral=market_neutral,
        n_trials=scored_trials,
    )
    assert outer_canary["passed"] and outer_wf is not None

    return {
        "arm": arm_name,
        "budget_used": len(records),
        "selected_champion_id": champion_item["experiment_id"],
        "selected_champion_name": champion_item["name"],
        "selected_strategy": champion_item["strategy"],
        "inner_valid_net_sharpe": champion_inner_wf["net_sharpe"],
        "inner_valid_rank_ic": champion_inner_wf["rank_ic"],
        "outer_blind_metrics": {
            "net_sharpe": outer_wf["net_sharpe"],
            "gross_sharpe": outer_wf["gross_sharpe"],
            "deflated_sharpe_ratio": outer_wf["deflated_sharpe_ratio"],
            "rank_ic": outer_wf["rank_ic"],
            "annual_return": outer_wf["annual_return"],
            "max_drawdown": outer_wf["max_drawdown"],
            "market_beta": outer_wf["market_beta"],
            "daily_turnover": outer_wf["daily_turnover"],
        },
        "total_tokens": total_tokens,
        "wall_time_seconds": round(time.monotonic() - t0, 4),
        "iterations": [
            {
                "experiment_id": r["experiment_id"],
                "name": r["name"],
                "decision": r["decision"],
                "inner_net_sharpe": r["metrics"]["net_sharpe"] if r["metrics"] else None,
                "inner_rank_ic": r["metrics"]["rank_ic"] if r["metrics"] else None,
            }
            for r in records
        ],
    }


def _build_mock_invokers(round_idx: int) -> tuple[Any, Any]:
    """Deterministic mock LLM invokers for offline CI testing of the 3-arm benchmark."""
    oneshot_proposals = [
        {
            "name": f"mock_os_rev5_r{round_idx}",
            "single_change": "test short-term reversal",
            "hypothesis": "mean reversion",
            "reasoning": "prior knowledge",
            "strategy": {"kind": "single_factor", "factor": "rev_5d", "ema_span": 1, "rebalance_buffer": 0.0, "weighting_mode": "equal"},
        },
        {
            "name": f"mock_os_lowvol_r{round_idx}",
            "single_change": "test low volatility",
            "hypothesis": "defensive factor",
            "reasoning": "prior knowledge",
            "strategy": {"kind": "single_factor", "factor": "low_vol_20d", "ema_span": 5, "rebalance_buffer": 0.2, "weighting_mode": "equal"},
        },
        {
            "name": f"mock_os_mom120_r{round_idx}",
            "single_change": "test 120d momentum",
            "hypothesis": "medium trend",
            "reasoning": "prior knowledge",
            "strategy": {"kind": "single_factor", "factor": "mom_120d", "ema_span": 5, "rebalance_buffer": 0.2, "weighting_mode": "equal"},
        },
        {
            "name": f"mock_os_mom12m_r{round_idx}",
            "single_change": "test 12m-1m momentum",
            "hypothesis": "long trend",
            "reasoning": "prior knowledge",
            "strategy": {"kind": "single_factor", "factor": "mom_252d_skip21", "ema_span": 5, "rebalance_buffer": 0.2, "weighting_mode": "equal"},
        },
        {
            "name": f"mock_os_volmom_r{round_idx}",
            "single_change": "test vol-scaled 120d momentum",
            "hypothesis": "risk scaling",
            "reasoning": "prior knowledge",
            "strategy": {"kind": "single_factor", "factor": "vol_scaled_mom_120d", "ema_span": 5, "rebalance_buffer": 0.2, "weighting_mode": "equal"},
        },
        {
            "name": f"mock_os_trend_r{round_idx}",
            "single_change": "test trend consistency",
            "hypothesis": "frog in the pan",
            "reasoning": "prior knowledge",
            "strategy": {"kind": "single_factor", "factor": "trend_consistency_20d", "ema_span": 5, "rebalance_buffer": 0.2, "weighting_mode": "equal"},
        },
        {
            "name": f"mock_os_blend_r{round_idx}",
            "single_change": "blend 12m mom and low vol",
            "hypothesis": "diversification",
            "reasoning": "prior knowledge",
            "strategy": {"kind": "weighted_blend", "weights": {"mom_252d_skip21": 0.6, "low_vol_20d": 0.4}, "ema_span": 8, "rebalance_buffer": 0.25, "weighting_mode": "equal"},
        },
    ]

    adaptive_sequence = [
        oneshot_proposals[3],
        {
            "name": f"mock_ad_crash_invvol_r{round_idx}",
            "single_change": "adapt: add crash-protected momentum + inv_vol",
            "hypothesis": "mitigate momentum crash and high turnover",
            "reasoning": "observed turnover drag on prior step",
            "strategy": {"kind": "single_factor", "factor": "crash_protected_mom_12m", "ema_span": 10, "rebalance_buffer": 0.35, "weighting_mode": "inv_vol"},
        },
        {
            "name": f"mock_ad_ridge_invvol_r{round_idx}",
            "single_change": "adapt: 4-factor Ridge + inv_vol + EMA(10)",
            "hypothesis": "combine orthogonal trend factors under risk-parity",
            "reasoning": "single factor improved Sharpe; test ridge blend",
            "strategy": {
                "kind": "walk_forward_ridge",
                "factors": ["crash_protected_mom_12m", "mom_252d_skip21", "vol_scaled_mom_120d", "vol_price_confirm_20d"],
                "ridge_alpha": 50.0,
                "horizon": 10,
                "ema_span": 10,
                "rebalance_buffer": 0.35,
                "weighting_mode": "inv_vol",
            },
        },
        oneshot_proposals[1],
        oneshot_proposals[2],
        oneshot_proposals[4],
        oneshot_proposals[5],
    ]

    def _oneshot_invoker(_prompt: str) -> tuple[str, dict[str, int]]:
        return json.dumps({"proposals": oneshot_proposals}), {"input_tokens": 420, "output_tokens": 380, "total_tokens": 800}

    step_counter = {"i": 0}

    def _adaptive_invoker(_prompt: str) -> tuple[str, dict[str, int]]:
        idx = min(step_counter["i"], len(adaptive_sequence) - 1)
        step_counter["i"] += 1
        return json.dumps(adaptive_sequence[idx]), {"input_tokens": 450, "output_tokens": 110, "total_tokens": 560}

    return _oneshot_invoker, _adaptive_invoker


def run_agent_value_benchmark(
    repo_root: Path,
    *,
    data_dir: Path | None = None,
    synthetic: bool = False,
    rounds: int = 1,
    budget: int = 8,
    backend_name: str = "http_api",
    mock_llm: bool = False,
    persist_outputs: bool = True,
) -> dict[str, Any]:
    """Run the 3-arm controlled benchmark (Rule-Fixed vs LLM-OneShot vs LLM-Adaptive)."""
    t_total = time.monotonic()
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
        panel = generate_synthetic_market_panel(n_days=1400, n_assets=16, seed=42)
        inner_start = panel.dates[int(panel.n_days * 0.55)]
        inner_end = panel.dates[int(panel.n_days * 0.78)]
        outer_start = panel.dates[int(panel.n_days * 0.78) + 1]
        outer_end = panel.dates[-1]
        data_source = "synthetic_market(1400d x 16)"
    else:
        target_dir = (data_dir or (repo_root / "data" / "quant")).resolve()
        panel = load_market_panel(
            target_dir,
            symbols=contract.get("universe"),
            max_date=str(contract["maximum_development_date"]),
            allow_test=False,
        )
        # Strict nested split strictly within <= 2024-06-30 (official test 2024-07..2025-12 locked!)
        inner_start, inner_end = "2022-01-01", "2023-06-30"
        outer_start, outer_end = "2023-07-01", "2024-06-30"
        data_source = f"public_etf_ohlcv({target_dir.name}, {panel.n_assets} ETFs)"

    inner_folds = walk_forward_fold_slices(panel.dates, valid_start=inner_start, valid_end=inner_end, n_folds=2)
    outer_blind_folds = walk_forward_fold_slices(panel.dates, valid_start=outer_start, valid_end=outer_end, n_folds=2)
    eda = run_train_eda(panel, train_end_idx=int(inner_folds[0]["train_end_idx"]))

    cost_bps = float(contract.get("transaction_cost_bps", 10.0))
    top_q = float(contract.get("top_quantile", 0.25))
    market_neutral = bool(contract.get("market_neutral", True))
    gate_cfg = dict(contract.get("acceptance_gate", {}))

    # Arm 1: Rule-Fixed (deterministic, run once and reused across rounds as fixed control)
    rule_res = _run_arm_search(
        arm_name="rule_fixed",
        panel=panel,
        inner_folds=inner_folds,
        outer_blind_folds=outer_blind_folds,
        eda=eda,
        gate_cfg=gate_cfg,
        cost_bps=cost_bps,
        top_q=top_q,
        market_neutral=market_neutral,
        budget=budget,
    )

    per_round: list[dict[str, Any]] = []
    arm_sharpes: dict[str, list[float]] = {"rule_fixed": [], "llm_oneshot": [], "llm_adaptive": []}
    arm_ics: dict[str, list[float]] = {"rule_fixed": [], "llm_oneshot": [], "llm_adaptive": []}
    arm_mdds: dict[str, list[float]] = {"rule_fixed": [], "llm_oneshot": [], "llm_adaptive": []}
    arm_tokens: dict[str, list[int]] = {"rule_fixed": [], "llm_oneshot": [], "llm_adaptive": []}

    for r_idx in range(1, max(1, int(rounds)) + 1):
        if mock_llm:
            os_inv, ad_inv = _build_mock_invokers(r_idx)
            oneshot = LLMOneShotPlanner(backend_name="mock_llm", repo_root=repo_root, invoker=os_inv)
            adaptive = LLMQuantStrategist(backend_name="mock_llm", repo_root=repo_root, invoker=ad_inv)
        else:
            oneshot = LLMOneShotPlanner(backend_name=backend_name, repo_root=repo_root, max_retries=2)
            adaptive = LLMQuantStrategist(backend_name=backend_name, repo_root=repo_root, max_retries=2)

        os_res = _run_arm_search(
            arm_name="llm_oneshot",
            panel=panel,
            inner_folds=inner_folds,
            outer_blind_folds=outer_blind_folds,
            eda=eda,
            gate_cfg=gate_cfg,
            cost_bps=cost_bps,
            top_q=top_q,
            market_neutral=market_neutral,
            budget=budget,
            oneshot_planner=oneshot,
        )
        ad_res = _run_arm_search(
            arm_name="llm_adaptive",
            panel=panel,
            inner_folds=inner_folds,
            outer_blind_folds=outer_blind_folds,
            eda=eda,
            gate_cfg=gate_cfg,
            cost_bps=cost_bps,
            top_q=top_q,
            market_neutral=market_neutral,
            budget=budget,
            adaptive_planner=adaptive,
        )
        for name, res in (("rule_fixed", rule_res), ("llm_oneshot", os_res), ("llm_adaptive", ad_res)):
            arm_sharpes[name].append(float(res["outer_blind_metrics"]["net_sharpe"]))
            arm_ics[name].append(float(res["outer_blind_metrics"]["rank_ic"]))
            arm_mdds[name].append(float(res["outer_blind_metrics"]["max_drawdown"]))
            arm_tokens[name].append(int(res["total_tokens"]))

        per_round.append(
            {
                "round": r_idx,
                "rule_fixed": rule_res,
                "llm_oneshot": os_res,
                "llm_adaptive": ad_res,
            }
        )

    def _agg(arm: str) -> dict[str, Any]:
        return {
            "outer_blind_net_sharpe_mean": round(float(np.mean(arm_sharpes[arm])), 6),
            "outer_blind_net_sharpe_std": round(float(np.std(arm_sharpes[arm])), 6),
            "outer_blind_rank_ic_mean": round(float(np.mean(arm_ics[arm])), 6),
            "outer_blind_max_drawdown_mean": round(float(np.mean(arm_mdds[arm])), 6),
            "mean_tokens": round(float(np.mean(arm_tokens[arm])), 1),
        }

    arm_summary = {arm: _agg(arm) for arm in ("rule_fixed", "llm_oneshot", "llm_adaptive")}
    contrasts = {
        "oneshot_minus_rule_blind_sharpe": round(
            arm_summary["llm_oneshot"]["outer_blind_net_sharpe_mean"]
            - arm_summary["rule_fixed"]["outer_blind_net_sharpe_mean"],
            6,
        ),
        "adaptive_minus_oneshot_blind_sharpe": round(
            arm_summary["llm_adaptive"]["outer_blind_net_sharpe_mean"]
            - arm_summary["llm_oneshot"]["outer_blind_net_sharpe_mean"],
            6,
        ),
        "adaptive_minus_rule_blind_sharpe": round(
            arm_summary["llm_adaptive"]["outer_blind_net_sharpe_mean"]
            - arm_summary["rule_fixed"]["outer_blind_net_sharpe_mean"],
            6,
        ),
        "feedback_loop_helped_over_oneshot": bool(
            arm_summary["llm_adaptive"]["outer_blind_net_sharpe_mean"]
            > arm_summary["llm_oneshot"]["outer_blind_net_sharpe_mean"]
        ),
    }

    report = {
        "schema_version": 1,
        "study": "agent_marginal_value_3arm_benchmark",
        "generated_at_utc": _utc_now(),
        "data_source": data_source,
        "data_hash": panel.data_hash,
        "test_access": False,
        "official_holdout_test_locked": True,
        "nested_split": {
            "inner_train": [panel.dates[0], inner_folds[0]["train_end_date"]],
            "inner_valid_visible": [inner_start, inner_end],
            "outer_blind_unseen": [outer_start, outer_end],
        },
        "budget_per_arm": budget,
        "rounds": max(1, int(rounds)),
        "llm_mode": "mock_llm" if mock_llm else backend_name,
        "protected_quant_files": integrity,
        "arm_summary": arm_summary,
        "causal_contrasts": contrasts,
        "per_round": per_round,
        "wall_time_seconds": round(time.monotonic() - t_total, 4),
    }

    if persist_outputs:
        out_path = repo_root / "reports" / "agent_value_benchmark.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 3-arm Agent Marginal Value Benchmark.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--agent-backend", default="http_api")
    parser.add_argument("--mock-llm", action="store_true", help="Use deterministic offline mock LLM for CI/testing")
    parser.add_argument("--no-persist", action="store_true")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    try:
        report = run_agent_value_benchmark(
            repo_root,
            data_dir=args.data_dir,
            synthetic=args.synthetic,
            rounds=args.rounds,
            budget=args.budget,
            backend_name=args.agent_backend,
            mock_llm=args.mock_llm,
            persist_outputs=not args.no_persist,
        )
    except Exception as exc:
        print(f"AGENT_VALUE_BENCHMARK=BLOCKED\nERROR={exc}\ntest_access=false", file=sys.stderr)
        return 2

    print(
        f"=== Study 3: 3-Arm Agent Marginal Value Benchmark ({report['data_source']}, "
        f"rounds={report['rounds']}, budget={report['budget_per_arm']}, mode={report['llm_mode']}) ==="
    )
    print(
        f"Nested Split (test_access=False): Inner Valid={report['nested_split']['inner_valid_visible']} | "
        f"Outer Blind UNSEEN={report['nested_split']['outer_blind_unseen']}"
    )
    for arm, label in (
        ("rule_fixed", "Arm 1 (Rule-Fixed)  "),
        ("llm_oneshot", "Arm 2 (LLM-OneShot) "),
        ("llm_adaptive", "Arm 3 (LLM-Adaptive)"),
    ):
        a = report["arm_summary"][arm]
        print(
            f"  {label} | Blind Sharpe={a['outer_blind_net_sharpe_mean']:+6.3f} (+/-{a['outer_blind_net_sharpe_std']:.3f}) | "
            f"Blind IC={a['outer_blind_rank_ic_mean']:+7.4f} | Blind MDD={a['outer_blind_max_drawdown_mean']*100:5.2f}% | "
            f"Tokens={a['mean_tokens']:.0f}"
        )
    c = report["causal_contrasts"]
    print(
        f"Causal Contrasts (Outer Blind Sharpe): "
        f"OneShot-Rule={c['oneshot_minus_rule_blind_sharpe']:+.3f} | "
        f"Adaptive-OneShot (pure feedback value)={c['adaptive_minus_oneshot_blind_sharpe']:+.3f} | "
        f"Adaptive-Rule={c['adaptive_minus_rule_blind_sharpe']:+.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
