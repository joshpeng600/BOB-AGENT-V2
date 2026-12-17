#!/usr/bin/env python3
"""Four-arm feedback study with frozen, nested development windows and metered planning."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.quant.benchmark_protocol import load_protocol, panel_through, protocol_hash, resolve_windows
from src.quant.canary import run_lookahead_canary_audit
from src.quant.data import (
    MarketPanel,
    generate_synthetic_market_panel,
    load_market_panel,
)
from src.quant.evaluator import evaluate_quant_gate, evaluate_walk_forward
from src.quant.factors import build_strategy_signal
from src.quant.integrity import quant_run_commit, verify_quant_protected_files
from src.quant.proposal_format import FORMAT
from src.quant.search_policy import EXTRA_ARMS, assess_target, design, feedback_target, policy_for
from src.quant.planner import (
    CAUSAL_FACTOR_CATALOG, SUPPORTED_STRATEGY_KINDS, CoveragePlanner, LLMOneShotPlanner, LLMQuantStrategist,
    PlannerBudgetError, PlannerLimits, ProposalValidationError,
)
from tools.quant_research_loop import DEFAULT_RESEARCH_PLAN, _build_reflection, run_train_eda


ARMS = ("rule_fixed", "llm_oneshot", "llm_no_feedback", "llm_adaptive")
CONTRASTS = {
    "oneshot_minus_rule_blind_sharpe": ("llm_oneshot", "rule_fixed"),
    "adaptive_minus_oneshot_blind_sharpe": ("llm_adaptive", "llm_oneshot"),
    "adaptive_minus_rule_blind_sharpe": ("llm_adaptive", "rule_fixed"),
    "adaptive_minus_no_feedback_blind_sharpe": ("llm_adaptive", "llm_no_feedback"),
}
FEEDBACK = "adaptive_minus_no_feedback_blind_sharpe"
INNER_METRICS = ("net_sharpe", "deflated_sharpe_ratio", "rank_ic", "max_drawdown", "daily_turnover", "market_beta")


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


def _planner_history(arm: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # All arms know the common baseline. Only the adaptive planner sees later outcomes.
    if arm != "llm_no_feedback":
        return records
    return [records[0]] + [
        {"experiment_id": item["experiment_id"], "strategy": item["strategy"]}
        for item in records[1:]
    ]


def _record(item: dict, canary: dict, metrics: dict | None, gate: dict) -> dict[str, Any]:
    decision = gate["decision"]
    return {
        "experiment_id": item["experiment_id"], "name": item["name"], "strategy": item["strategy"],
        "canary_audit": canary, "decision": decision,
        "metrics": {k: metrics[k] for k in INNER_METRICS} if metrics else None,
        "inner_net_sharpe": metrics["net_sharpe"] if metrics else None,
        "inner_rank_ic": metrics["rank_ic"] if metrics else None,
        "reflection": _build_reflection(item["experiment_id"], decision, metrics, canary, gate),
    }


def _run_arm_search(
    arm: str, planner: LLMQuantStrategist | None, *, panel: MarketPanel, inner_folds: list,
    eda: dict, gate_cfg: dict, evaluation: dict, budget: int, baseline: dict, base_wf: dict,
) -> dict[str, Any]:
    """Select an inner winner using a panel physically truncated before the outer period."""
    start = time.monotonic()
    records = [baseline]
    champion, best = baseline, base_wf
    scored = 1
    result = {"arm": arm, "iterations": records, "status": "completed", "outer_blind_metrics": None}
    try:
        if arm == "llm_oneshot":
            if not isinstance(planner, LLMOneShotPlanner):
                raise ValueError("Missing one-shot planner")
            plan, _ = planner.propose_plan(eda=eda, baseline_record=baseline, n_proposals=budget - 1)
        elif arm == "rule_fixed":
            plan = DEFAULT_RESEARCH_PLAN[1:budget]
        elif planner is None:
            raise ValueError("Missing sequential planner")
        for step in range(1, budget):
            target = None
            if arm in ("llm_adaptive", "llm_no_feedback", *EXTRA_ARMS):
                if isinstance(planner, CoveragePlanner) and planner.policy.feedback:
                    target = feedback_target(records, planner.policy.dedup)
                item, _ = planner.propose(
                    eda=eda, history=_planner_history(arm, records), experiment_id=f"qexp_{step:03d}",
                )
            else:
                item = plan[step - 1]
            canary, wf = _evaluate_candidate_on_folds(
                panel, item["strategy"], inner_folds, n_trials=scored + 1, **evaluation,
            )
            if wf is None:
                gate = {"decision": "REJECT_LOOKAHEAD", "reason": canary["reason"]}
            else:
                scored += 1
                gate = evaluate_quant_gate(best, wf, canary, gate_cfg)
                if gate["decision"] == "KEEP":
                    champion, best = item, wf
            record = _record(item, canary, wf, gate)
            if isinstance(planner, CoveragePlanner):
                record.update(hypothesis=item["hypothesis"], single_change=item["single_change"],
                              failed_checks=[k for k, ok in gate.get("checks", {}).items() if not ok])
                if target:
                    record["feedback_test"] = assess_target(target, records[-1]["strategy"], item["strategy"], wf)
            records.append(record)
        result.update(
            selected_champion_id=champion["experiment_id"], selected_champion_name=champion["name"],
            selected_strategy=champion["strategy"], inner_valid_net_sharpe=best["net_sharpe"],
            inner_valid_rank_ic=best["rank_ic"],
        )
    except (PlannerBudgetError, ProposalValidationError) as exc:
        result.update(status="failed", error=str(exc))
    except (OSError, RuntimeError, ValueError, ArithmeticError, subprocess.SubprocessError) as exc:
        result.update(status="failed", error=type(exc).__name__)
    calls = planner.call_log if planner else []
    result.update(
        budget_used=len(records), scored_trials=scored, calls=calls, actual_calls=len(calls),
        retries=sum(c["attempt"] > 1 for c in calls),
        failed_calls=sum(c["status"] != "accepted" for c in calls),
        canary_blocks=len(records) - scored,
        usage_complete=all(c["usage_known"] for c in calls),
        wall_time_seconds=round(time.monotonic() - start, 4),
    )
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        result[key] = sum(c[key] for c in calls)
    return result


def _score_selection(result: dict, panel: MarketPanel, folds: list, evaluation: dict,
                     baseline_outer: dict, gate_cfg: dict) -> None:
    """One outer evaluation of the locked champion. No return path to the planner."""
    if result["status"] != "completed":
        return
    start = time.monotonic()
    promoted = result["selected_champion_id"] != DEFAULT_RESEARCH_PLAN[0]["experiment_id"]
    try:
        canary, wf = _evaluate_candidate_on_folds(
            panel, result["selected_strategy"], folds, n_trials=result["scored_trials"], **evaluation,
        )
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        result.update(status="failed", error=f"outer_evaluation:{type(exc).__name__}")
        return
    if wf is None:
        result.update(status="failed", error="outer_canary_failed")
        return
    if promoted:
        result["outer_gate"] = evaluate_quant_gate(baseline_outer, wf, canary, gate_cfg)
        result["false_promotion"] = result["outer_gate"]["decision"] != "KEEP"
    else:
        result["false_promotion"] = None
    result["outer_blind_metrics"] = {k: wf[k] for k in (*INNER_METRICS, "gross_sharpe", "annual_return")}
    result["outer_delta_vs_baseline"] = round(wf["net_sharpe"] - baseline_outer["net_sharpe"], 6)
    result["wall_time_seconds"] = round(result["wall_time_seconds"] + time.monotonic() - start, 4)


def _build_mock_invokers(round_idx: int, n_proposals: int = 7) -> tuple[Any, Any]:
    """Identically seeded sequential fixtures deliberately ignore feedback in both arms."""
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
        return json.dumps({"proposals": oneshot_proposals[:n_proposals]}), {"input_tokens": 420, "output_tokens": 380, "total_tokens": 800}

    # A different permutation per seed, never a pre-programmed advantage for feedback.
    np.random.default_rng(round_idx).shuffle(adaptive_sequence)
    step_counter = {"i": 0}

    def _adaptive_invoker(_prompt: str) -> tuple[str, dict[str, int]]:
        idx = step_counter["i"]
        step_counter["i"] += 1
        return json.dumps(adaptive_sequence[idx]), {"input_tokens": 450, "output_tokens": 110, "total_tokens": 560}

    return _oneshot_invoker, _adaptive_invoker


def _mock_coverage(prompt):
    """Offline fixture following the same family and feedback rules, never used by HTTP."""
    from tools.quant_decoder import TEXT, proposal_grammar

    def line(prefix):
        return next((s[len(prefix):] for s in prompt.splitlines() if s.startswith(prefix)), None)

    entries = json.loads(line("Previous experiments: "))
    batch = line('Return {"proposals":[...]} in this exact order: ')
    focus = line("Next falsifiable objective relative to the last inner result: ")
    generator = proposal_grammar({
        "format": FORMAT, "prior": [r["strategy"] for r in entries],
        "batch_size": len(json.loads(batch)) if batch else 0,
        "coverage": {"dedup": "Within each kind use a new" in prompt, "focus": json.loads(focus) if focus else None},
    })
    pieces = []
    options = next(generator)
    while True:
        if options is TEXT:
            part = 'test"'
        else:
            part = next((end for end in ("}", "]", ",") if end in options), options[0])
        pieces.append(part)
        try:
            options = generator.send(part)
        except StopIteration:
            break
    return "".join(pieces), {"input_tokens": 450, "output_tokens": 110, "total_tokens": 560}


def _make_planner(arm: str, root: Path, protocol: dict, seed: int) -> LLMQuantStrategist:
    limits = protocol["budget"]
    invoker = None
    diverse = "search_design" in protocol
    if protocol["backend"] == "mock_llm":
        if diverse:
            invoker = _mock_coverage
        else:
            one, sequential = _build_mock_invokers(seed, limits["experiments"] - 1)
            invoker = one if arm == "llm_oneshot" else sequential
    cls = LLMOneShotPlanner if arm == "llm_oneshot" else LLMQuantStrategist
    kwargs = dict(
        backend_name=protocol["backend"], repo_root=root, invoker=invoker,
        model=protocol["model"], seed=seed, max_retries=limits["max_retries"],
        limits=PlannerLimits(limits["max_calls"], limits["max_total_tokens"], limits["max_output_tokens"]),
    )
    if diverse:
        return CoveragePlanner(policy=policy_for(arm), **kwargs)
    return cls(structured=protocol.get("proposal_format") == FORMAT, **kwargs)


def _run_window(root: Path, protocol: dict, window: dict, panel: MarketPanel) -> list[dict[str, Any]]:
    inner = window["inner_folds"]
    outer = window["outer_folds"]
    evaluation = protocol["evaluation"]
    gate = protocol["acceptance_gate"]
    search_panel = panel_through(panel, inner[-1]["eval_end_idx"])
    eda = run_train_eda(search_panel, inner[0]["train_end_idx"])
    base = DEFAULT_RESEARCH_PLAN[0]
    audit, base_wf = _evaluate_candidate_on_folds(search_panel, base["strategy"], inner, n_trials=1, **evaluation)
    if base_wf is None:
        raise RuntimeError("Shared inner baseline failed causality audit")
    baseline = _record(base, audit, base_wf, {"decision": "BASELINE"})
    search = dict(
        panel=search_panel, inner_folds=inner, eda=eda, gate_cfg=gate, evaluation=evaluation,
        budget=protocol["budget"]["experiments"], baseline=baseline, base_wf=base_wf,
    )
    rule = _run_arm_search("rule_fixed", None, **search)
    # The extra leave-one-out controls share the same inner baseline and are also
    # locked before outer scoring. The four-arm summary never pools their costs.
    arms = ARMS + EXTRA_ARMS if "search_design" in protocol else ARMS
    rows = []
    for idx in range(protocol["rounds"]):
        seed = protocol["first_seed"] + idx
        row = {"window_id": window["id"], "round": idx + 1, "seed": seed, "rule_fixed": rule}
        for arm in arms[1:]:
            row[arm] = _run_arm_search(arm, _make_planner(arm, root, protocol, seed), **search)
        rows.append(row)

    # All choices for all repeats of this window are locked before any outer outcomes are computed.
    scoring_panel = panel_through(panel, outer[-1]["eval_end_idx"])
    _, outer_base = _evaluate_candidate_on_folds(scoring_panel, base["strategy"], outer, n_trials=1, **evaluation)
    if outer_base is None:
        raise RuntimeError("Shared outer baseline failed causality audit")
    window["outer_baseline_net_sharpe"] = outer_base["net_sharpe"]
    for row in rows:
        for arm in arms:
            if arm == "rule_fixed" and row["round"] > 1:
                continue
            _score_selection(row[arm], scoring_panel, outer, evaluation, outer_base, gate)
        row["paired_deltas"] = paired_deltas(row)
    return rows


def paired_deltas(row: dict) -> dict[str, float | None]:
    deltas = {}
    for key, (left, right) in CONTRASTS.items():
        a, b = row[left], row[right]
        matched = a["status"] == b["status"] == "completed"
        if key == FEEDBACK:
            matched = matched and a["actual_calls"] == b["actual_calls"]
        deltas[key] = (
            round(a["outer_blind_metrics"]["net_sharpe"] - b["outer_blind_metrics"]["net_sharpe"], 6)
            if matched else None
        )
    return deltas


def mean_available(values: list) -> float | None:
    valid = [x for x in values if x is not None]
    return round(float(np.mean(valid)), 6) if valid else None


def summarize_arms(rows: list[dict]) -> dict:
    summary = {}
    for arm in ARMS:
        runs = [row[arm] for row in rows if arm != "rule_fixed" or row["round"] == 1]
        complete = [r for r in runs if r["status"] == "completed"]
        metrics = [r["outer_blind_metrics"] for r in complete]
        sharpes = [m["net_sharpe"] for m in metrics]
        summary[arm] = {
            "runs": len(runs), "completed": len(complete), "failed": len(runs) - len(complete),
            "outer_blind_net_sharpe_mean": mean_available(sharpes),
            "outer_blind_net_sharpe_std": round(float(np.std(sharpes)), 6) if sharpes else None,
            "outer_blind_rank_ic_mean": mean_available([m["rank_ic"] for m in metrics]),
            "outer_blind_max_drawdown_mean": mean_available([m["max_drawdown"] for m in metrics]),
            "mean_tokens": mean_available([r["total_tokens"] for r in runs if r["usage_complete"]]),
            "usage_complete": all(r["usage_complete"] for r in runs),
            "promotions": sum(r["false_promotion"] is not None for r in complete),
            "false_promotions": sum(r["false_promotion"] is True for r in complete),
            **{k: sum(r[k] for r in runs) for k in (
                "actual_calls", "failed_calls", "retries", "input_tokens", "output_tokens",
                "total_tokens", "budget_used", "scored_trials", "canary_blocks",
            )},
        }
    return summary


def _write_report(report: dict, output_dir: Path) -> None:
    """Publish the JSON and flat result table together in a new run directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    label = report["generated_at_utc"].replace(":", "").replace(".", "-")
    destination = output_dir / f"{label}-{report['protocol_sha256'][:10]}"
    report["output_dir"] = str(destination)
    with tempfile.TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary) / "run"
        stage.mkdir()
        (stage / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
        fields = [
            "window_id", "round", "seed", "arm", "status", "error", "budget_used", "scored_trials",
            "canary_blocks", "actual_calls", "failed_calls", "retries", "input_tokens", "output_tokens",
            "total_tokens", "usage_complete", "selected_champion_id", "inner_valid_net_sharpe",
            "outer_net_sharpe", "outer_delta_vs_baseline", "false_promotion", "wall_time_seconds",
            "protocol_sha256",
        ]
        with (stage / "results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in report["per_round"]:
                for arm in (ARMS + EXTRA_ARMS if "search_design" in report["protocol"] else ARMS):
                    if arm == "rule_fixed" and row["round"] > 1:
                        continue
                    run = row[arm]
                    writer.writerow({
                        **run, "window_id": row["window_id"], "round": row["round"], "seed": row["seed"],
                        "outer_net_sharpe": (run["outer_blind_metrics"] or {}).get("net_sharpe"),
                        "protocol_sha256": report["protocol_sha256"],
                    })
        stage.rename(destination)


def run_agent_value_benchmark(
    repo_root: Path,
    *,
    data_dir: Path | None = None,
    synthetic: bool = False,
    rounds: int | None = None,
    budget: int | None = None,
    backend_name: str = "http_api",
    mock_llm: bool = False,
    structured: bool = False,
    diverse_study: bool = False,
    persist_outputs: bool = True,
    protocol_path: Path | None = None,
    expected_protocol_sha256: str | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    start = time.monotonic()
    repo_root = repo_root.resolve()
    integrity = verify_quant_protected_files(repo_root)
    if not integrity["all_ok"]:
        raise RuntimeError(f"Quant protected files integrity check failed: {integrity}")
    contract = json.loads((repo_root / "governance/quant_task_contract.json").read_text(encoding="utf-8"))
    protocol = load_protocol(
        protocol_path or repo_root / "configs/benchmarks/agent_value_v2.json", contract,
        plan_size=len(DEFAULT_RESEARCH_PLAN), budget=budget, rounds=rounds,
    )
    if synthetic:
        panel = generate_synthetic_market_panel(**protocol["synthetic"])
        source = f"synthetic_market({panel.n_days}d x {panel.n_assets})"
    else:
        target = (data_dir or repo_root / "data/quant").resolve()
        panel = load_market_panel(
            target, symbols=contract["universe"], max_date=contract["maximum_development_date"], allow_test=False,
        )
        source = f"public_etf_ohlcv({target.name}, {panel.n_assets} ETFs)"
    windows = resolve_windows(panel, protocol)
    backend = "mock_llm" if mock_llm else backend_name
    model = backend
    if backend == "http_api":
        model = os.environ.get("BOB_AGENT_API_MODEL", "").strip() or "gpt-4.1-mini"
    protocol.update(
        backend=backend, model=model, data_hash=panel.data_hash, data_mode="synthetic" if synthetic else "development",
        acceptance_gate=contract["acceptance_gate"], maximum_development_date=contract["maximum_development_date"],
        evaluation={"cost_bps": contract["transaction_cost_bps"], "top_q": contract["top_quantile"],
                    "market_neutral": contract["market_neutral"]},
        protected_hashes={item["path"]: item["actual_sha256"] for item in integrity["files"]},
        candidate_space={"factors": list(CAUSAL_FACTOR_CATALOG), "kinds": list(SUPPORTED_STRATEGY_KINDS)},
        arms=list(ARMS), fixed_plan_sha256=protocol_hash({"plan": DEFAULT_RESEARCH_PLAN}),
    )
    if "proposal_format" in protocol:
        raise ValueError("Use --structured to select the proposal format")
    if "search_design" in protocol:
        raise ValueError("Use --diverse-study to select the coverage and ablation design")
    if diverse_study:
        protocol["search_design"] = design()
    if structured or diverse_study:
        if backend not in ("http_api", "mock_llm"):
            raise ValueError("Structured decoding needs the constrained HTTP adapter or a mock")
        protocol["proposal_format"] = FORMAT
    digest = protocol_hash(protocol)
    if expected_protocol_sha256 is not None and digest != expected_protocol_sha256:
        raise ValueError("Effective protocol SHA-256 mismatch before search")
    if backend == "http_api" and not any(os.environ.get(k, "").strip() for k in (
        "BOB_AGENT_API_BASE_URL", "BOB_AGENT_API_KEY", "OPENAI_API_KEY",
    )):
        raise ValueError("HTTP backend is unconfigured. Use --mock-llm for offline execution.")
    commit_sha = quant_run_commit(repo_root)
    rows = []
    for window in windows:
        group = _run_window(repo_root, protocol, window, panel)
        window["paired_contrasts"] = {key: mean_available([r["paired_deltas"][key] for r in group]) for key in CONTRASTS}
        window["matched_feedback_pairs"] = sum(r["paired_deltas"][FEEDBACK] is not None for r in group)
        window["arm_summary"] = summarize_arms(group)
        rows.extend(group)
    summary = summarize_arms(rows)
    contrasts = {key: mean_available([w["paired_contrasts"][key] for w in windows]) for key in CONTRASTS}
    report = {
        "schema_version": 2, "study": "agent_marginal_value_4arm_benchmark", "generated_at_utc": _utc_now(),
        "status": "partial" if any(a["failed"] for a in summary.values()) else "completed",
        "commit_sha": commit_sha, "protocol": protocol, "protocol_sha256": digest,
        "data_source": source, "data_hash": panel.data_hash, "test_access": False,
        "official_holdout_test_locked": True, "windows": windows,
        "budget_per_arm": protocol["budget"]["experiments"], "rounds": protocol["rounds"], "llm_mode": backend,
        "protected_quant_files": integrity, "arm_summary": summary, "causal_contrasts": contrasts,
        "matched_feedback_pairs": sum(w["matched_feedback_pairs"] for w in windows),
        "matched_feedback_windows": sum(w["matched_feedback_pairs"] > 0 for w in windows),
        "per_round": rows, "wall_time_seconds": round(time.monotonic() - start, 4),
    }
    if diverse_study:
        report["ablation_status"] = "completed" if all(
            row[a]["status"] == "completed" for row in rows for a in (*EXTRA_ARMS, "llm_adaptive", "llm_no_feedback")
        ) else "partial"
    if persist_outputs:
        _write_report(report, output_dir or repo_root / "artifacts/agent_value")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--expect-protocol-sha256")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--agent-backend", default="http_api")
    parser.add_argument("--diverse-study", action="store_true", help="Four arms plus two leave-one-out controls")
    parser.add_argument("--structured", action="store_true", help="Use quant-json-v1 with local constrained decoding")
    parser.add_argument("--mock-llm", action="store_true", help="Use deterministic offline responses")
    parser.add_argument("--output-dir", type=Path, help="Parent directory for a new report and results CSV")
    parser.add_argument("--no-persist", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = run_agent_value_benchmark(
            Path(__file__).resolve().parents[1], data_dir=args.data_dir, synthetic=args.synthetic,
            rounds=args.rounds, budget=args.budget, backend_name=args.agent_backend, mock_llm=args.mock_llm,
            structured=args.structured, diverse_study=args.diverse_study,
            protocol_path=args.protocol, expected_protocol_sha256=args.expect_protocol_sha256,
            output_dir=args.output_dir, persist_outputs=not args.no_persist,
        )
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        print(f"AGENT_VALUE_BENCHMARK=BLOCKED\nERROR={exc}\ntest_access=false", file=sys.stderr)
        return 2
    print(f"Study 3 | {report['data_source']} | {report['llm_mode']} | test_access=false")
    print(f"protocol_sha256={report['protocol_sha256']}")
    for arm, totals in report["arm_summary"].items():
        print(f"{arm}: completed={totals['completed']}/{totals['runs']} "
              f"calls={totals['actual_calls']} retries={totals['retries']} failed_calls={totals['failed_calls']} "
              f"tokens={totals['total_tokens']} usage_complete={totals['usage_complete']}")
    print(f"Matched feedback pairs={report['matched_feedback_pairs']} across "
          f"{report['matched_feedback_windows']} windows | delta={report['causal_contrasts'][FEEDBACK]}")
    if "output_dir" in report:
        print(f"Output: {report['output_dir']}")
    if "ablation_status" in report:
        print(f"Ablation runs: {report['ablation_status']}")
    return 0 if report["status"] == report.get("ablation_status", "completed") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
