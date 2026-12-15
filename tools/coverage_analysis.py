#!/usr/bin/env python3
"""Validate a frozen coverage study, then compare matched searches and mechanism costs."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.quant.benchmark_protocol import panel_through, protocol_hash, resolve_windows
from src.quant.data import load_market_panel
from src.quant.factors import build_strategy_signal
from src.quant.planner import validate_quant_proposal
from src.quant.proposal_format import FORMAT, strategy_key
from src.quant.search_policy import (
    CONTROLS, EXTRA_ARMS, SCHEDULE, assess_target, design, feedback_target, policy_for, signature,
)
from tools.agent_value_benchmark import ARMS, mean_available
from tools.feedback_tables import build_tables, export_tables, reconcile_transport


def check_arm(arm, run, limits):
    """Validate the extra controls as strictly as the primary runs, including unsuccessful attempts."""
    calls = run["calls"]
    iterations = run["iterations"]
    completed = run["status"] == "completed"
    if (run["arm"] != arm or run["status"] not in ("completed", "failed")
            or completed != (run["outer_blind_metrics"] is not None)
            or not 1 <= len(iterations) == run["budget_used"] <= limits["experiments"]
            or len(calls) != run["actual_calls"] or len(calls) > limits["max_calls"]
            or run["retries"] != sum(c["attempt"] > 1 for c in calls)
            or run["failed_calls"] != sum(c["status"] != "accepted" for c in calls)
            or run["usage_complete"] is not all(c["usage_known"] for c in calls)
            or run["scored_trials"] != sum(it["metrics"] is not None for it in iterations)
            or run["canary_blocks"] != len(iterations) - run["scored_trials"]):
        raise ValueError(f"Inconsistent run: {arm}")
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        if any(type(c[key]) is not int or c[key] < 0 for c in calls) or sum(c[key] for c in calls) != run[key]:
            raise ValueError(f"Invalid {key}: {arm}")
    for call in calls:
        if (not 1 <= call["attempt"] <= limits["max_retries"] + 1
                or (call["usage_known"] and call["total_tokens"] < call["input_tokens"] + call["output_tokens"])):
            raise ValueError("Inconsistent call ledger")
    if completed:
        expected = 1 if arm == "llm_oneshot" else limits["experiments"] - 1
        if (len(iterations) != limits["experiments"] or not run["usage_complete"]
                or len(calls) - run["failed_calls"] != expected
                or any(c["output_tokens"] > limits["max_output_tokens"] for c in calls)
                or run["total_tokens"] > limits["max_total_tokens"]):
            raise ValueError("Invalid completion or budget")
        winner = [it for it in iterations if it["decision"] in ("KEEP", "BASELINE")][-1]
        if (winner["strategy"] != run["selected_strategy"]
                or winner["experiment_id"] != run["selected_champion_id"]):
            raise ValueError("Winner disagrees with the inner decisions")

    policy = policy_for(arm)
    seen = {signature(iterations[0]["strategy"])}
    for step, item in enumerate(iterations[1:], 1):
        if item["experiment_id"] != f"qexp_{step:03d}":
            raise ValueError("Invalid experiment order")
        strategy = validate_quant_proposal(item, experiment_id=item["experiment_id"])["strategy"]
        identity = signature(strategy)
        if (strategy != item["strategy"] or SCHEDULE[step-1] not in ("any", identity[0])
                or (policy.dedup and identity in seen)):
            raise ValueError("Unexpected family or repeated signal set")
        seen.add(identity)
        if not isinstance(item["hypothesis"], str) or not item["hypothesis"].strip():
            raise ValueError("Missing proposal hypothesis")
        target = feedback_target(iterations[:step], policy.dedup) if policy.feedback else None
        expected = assess_target(target, iterations[step-1]["strategy"], strategy, item["metrics"]) if target else None
        if expected != item.get("feedback_test") or (expected and not expected["followed"]):
            raise ValueError("Feedback trace disagrees with the inner results")


def check_studies(previous, current):
    for report in (previous, current):
        build_tables(report)
    spec = previous["protocol"]
    if (previous.get("llm_mode") != spec["backend"] or current.get("llm_mode") != spec["backend"]
            or "search_design" in spec or spec.get("proposal_format") != FORMAT
            or protocol_hash(dict(spec, search_design=design())) != current["protocol_sha256"]):
        raise ValueError("The only change allowed is the frozen coverage design")
    complete = True
    for old, row in zip(previous["per_round"], current["per_round"]):
        for key in ("status", "selected_strategy", "outer_blind_metrics"):
            if old["rule_fixed"].get(key) != row["rule_fixed"].get(key):
                raise ValueError("Fixed control drift")
        for arm in ARMS[1:] + EXTRA_ARMS:
            check_arm(arm, row[arm], spec["budget"])
            if row[arm]["iterations"][0] != row["rule_fixed"]["iterations"][0]:
                raise ValueError("Inner baseline mismatch")
            if arm != "llm_oneshot" and row[arm]["status"] != "completed":
                complete = False
    if current["ablation_status"] != ("completed" if complete else "partial"):
        raise ValueError("Wrong ablation completion flag")


def mean_absolute_correlation(a, b):
    """Mean absolute cross-sectional Pearson correlation, excluding undefined dates."""
    valid = np.isfinite(a) & np.isfinite(b)
    n = valid.sum(axis=1)

    def center(x):
        masked = np.where(valid, x, 0)
        return np.where(valid, masked - (masked.sum(axis=1) / np.maximum(n, 1))[:, None], 0)

    x, y = center(a), center(b)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    ok = (n >= 3) & (denom > 0)
    if not np.any(ok):
        return None
    return float(np.mean(np.abs((x * y).sum(axis=1)[ok] / denom[ok])))


def signal_diagnostic(report, data_dir):
    """Rebuild inner signals only, with each fold's fit cutoff. No selection or outer scoring."""
    spec = report["protocol"]
    contract = json.loads((Path(__file__).resolve().parents[1] / "governance/quant_task_contract.json").read_text())
    panel = load_market_panel(data_dir, symbols=contract["universe"],
                              max_date=contract["maximum_development_date"], allow_test=False)
    if panel.data_hash != report["data_hash"] or spec["data_mode"] != "development":
        raise ValueError("Development data mismatch")
    folds = {w["id"]: w["inner_folds"] for w in resolve_windows(panel, spec)}

    @lru_cache(maxsize=512)
    def signal(window, encoded):
        parts = []
        for fold in folds[window]:
            lo, hi = fold["eval_start_idx"], fold["eval_end_idx"]
            fitted, _ = build_strategy_signal(panel_through(panel, hi), json.loads(encoded),
                                              train_end_idx=fold["train_end_idx"])
            parts.append(fitted[lo:hi+1])
        return np.concatenate(parts, axis=0)

    def similarity(window, proposals):
        signals = [signal(window, json.dumps(p["strategy"], sort_keys=True))
                   for p in proposals if p["metrics"] is not None]
        corrs = [mean_absolute_correlation(a, b) for a, b in itertools.combinations(signals, 2)]
        return mean_available(corrs)

    return similarity


def ablation_rows(report):
    """One row per planned pair, even when an arm fails or incurs an extra repair."""
    rows = []
    for r in report["per_round"]:
        full = r["llm_adaptive"]
        for mechanism, control in CONTROLS.items():
            off = r[control]
            complete = full["status"] == off["status"] == "completed"
            matched = complete and full["actual_calls"] == off["actual_calls"]
            left = (full["outer_blind_metrics"] or {}).get("net_sharpe")
            right = (off["outer_blind_metrics"] or {}).get("net_sharpe")
            rows.append({
                "mechanism": mechanism, "control": control, "window_id": r["window_id"], "seed": r["seed"],
                "matched": matched, "exclusion": "" if matched else "unequal_calls" if complete else "failed",
                "on_status": full["status"], "off_status": off["status"],
                "on_calls": full["actual_calls"], "off_calls": off["actual_calls"],
                "on_failed_calls": full["failed_calls"], "off_failed_calls": off["failed_calls"],
                "on_tokens": full["total_tokens"] if full["usage_complete"] else None,
                "off_tokens": off["total_tokens"] if off["usage_complete"] else None,
                "on_sharpe": left, "off_sharpe": right,
                "same_winner": (strategy_key(full["selected_strategy"]) == strategy_key(off["selected_strategy"])
                                if complete else None),
                "on_minus_off": round(left - right, 6) if matched else None,
            })
    return rows


def summarize_contrasts(rows):
    summaries = []
    windows = list(dict.fromkeys(row["window_id"] for row in rows))
    for mechanism, control in CONTROLS.items():
        contrasts = [r for r in rows if r["mechanism"] == mechanism]
        for window in [None, *windows]:
            group = [r for r in contrasts if window is None or r["window_id"] == window]
            by_window = [mean_available([r["on_minus_off"] for r in group if r["window_id"] == w]) for w in windows]
            summary = {
                "mechanism": mechanism, "control": control, "window_id": window or "all",
                "planned": len(group), "matched": sum(r["matched"] for r in group),
                "matched_windows": sum(v is not None for v in by_window),
                "on_minus_off": mean_available(by_window),
            }
            for side in ("on", "off"):
                summary[side + "_completed"] = sum(r[side + "_status"] == "completed" for r in group)
                for suffix in ("_calls", "_failed_calls", "_tokens"):
                    key = side + suffix
                    summary[key] = sum(r[key] for r in group) if all(r[key] is not None for r in group) else None
            summaries.append(summary)
    return summaries


def diagnostics(report, similarity=None):
    current = "search_design" in report["protocol"]
    arms = ARMS + EXTRA_ARMS if current else ARMS
    runs, actions = [], []
    for row in report["per_round"]:
        for arm in arms:
            if arm == "rule_fixed" and row["round"] > 1:
                continue
            run = row[arm]
            proposals = run["iterations"][1:]
            counts = Counter(p["strategy"]["kind"] for p in proposals)
            sets = {signature(p["strategy"]) for p in run["iterations"]}
            meta = {"window_id": row["window_id"], "seed": row["seed"], "arm": arm}
            runs.append({
                "study": "coverage" if current else "previous", **meta,
                "status": run["status"], "error": run.get("error"), "proposals": len(proposals),
                **{kind: counts[kind] for kind in SCHEDULE[:3]},
                "families": len(counts), "new_factor_sets": len(sets) - 1,
                "repeat_slots": len(proposals) + 1 - len(sets),
                "signal_similarity": (similarity(row["window_id"], proposals)
                                      if arm != "rule_fixed" and similarity and run["status"] == "completed" else None),
                "calls": run["actual_calls"], "failed_calls": run["failed_calls"], "retries": run["retries"],
                "tokens": run["total_tokens"] if run["usage_complete"] else None,
                "outer_net_sharpe": (run["outer_blind_metrics"] or {}).get("net_sharpe"),
                "winner": run.get("selected_champion_id"), "false_promotion": run.get("false_promotion"),
            })
            for index, p in enumerate(proposals):
                if "feedback_test" in p:
                    source = run["iterations"][index]
                    actions.append({**meta, "experiment_id": p["experiment_id"], **p["feedback_test"],
                                    "source_decision": source["decision"],
                                    "source_strategy": json.dumps(source["strategy"], sort_keys=True),
                                    "proposal": json.dumps(p["strategy"], sort_keys=True),
                                    "hypothesis": p["hypothesis"], "single_change": p["single_change"]})
    return runs, actions


def compare_runs(before, after):
    results = []
    for arm in ARMS:
        left, right = [[r for r in table if r["arm"] == arm] for table in (before, after)]
        if [(r["window_id"], r["seed"]) for r in left] != [(r["window_id"], r["seed"]) for r in right]:
            raise ValueError("Mismatched arm schedule")
        deltas = []
        for a, b in zip(left, right):
            if a["status"] == b["status"] == "completed":
                deltas.append((a["window_id"], b["outer_net_sharpe"] - a["outer_net_sharpe"]))
        result = {"arm": arm, "common_completions": len(deltas),
                  "sharpe_change": mean_available([mean_available([v for k, v in deltas if k == w])
                                                   for w in sorted({k for k, _ in deltas})])}
        for name, group in (("before", left), ("after", right)):
            result[name + "_completed"] = sum(r["status"] == "completed" for r in group)
            for key in ("calls", "failed_calls", "tokens", "proposals", "new_factor_sets", "repeat_slots",
                        "single_factor", "weighted_blend", "walk_forward_ridge"):
                values = [r[key] for r in group]
                result[f"{name}_{key}"] = sum(values) if None not in values else None
            for key in ("families", "signal_similarity", "outer_net_sharpe"):
                result[f"{name}_{key}"] = mean_available([r[key] for r in group if r["status"] == "completed"])
        results.append(result)
    return results


def export(previous_path: Path, path: Path, log: Path, data_dir: Path | None = None):
    previous, report = [json.loads(p.read_text(encoding="utf-8")) for p in (previous_path, path)]
    check_studies(previous, report)
    receipts = reconcile_transport(report, log)
    first = {}
    for item in receipts:
        key = (item["window_id"], item["seed"], item["arm"])
        first.setdefault(key, item["request_sha256"])
    for row in report["per_round"]:
        step_one = [first.get((row["window_id"], row["seed"], arm)) for arm in ARMS[2:]]
        if report["llm_mode"] == "http_api" and step_one[0] != step_one[1]:
            raise ValueError("Sequential arms did not receive the same initial request")
    similarity = signal_diagnostic(report, data_dir) if data_dir else None
    old_runs, _ = diagnostics(previous, similarity)
    runs, actions = diagnostics(report, similarity)
    pairs = ablation_rows(report)
    tables = {"ablation_pairs.csv": pairs, "ablation_summary.csv": summarize_contrasts(pairs),
              "search_diagnostics.csv": old_runs + runs, "feedback_trace.csv": actions,
              "week_comparison.csv": compare_runs(old_runs, runs)}
    export_tables(path, log)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        for name, entries in tables.items():
            with (Path(staging) / name).open("w", newline="", encoding="utf-8") as stream:
                fields = list(entries[0]) if entries else []
                writer = csv.DictWriter(stream, fieldnames=fields + ["previous_sha256", "protocol_sha256"])
                writer.writeheader()
                for entry in entries:
                    writer.writerow({**entry, "previous_sha256": previous["protocol_sha256"],
                                     "protocol_sha256": report["protocol_sha256"]})
        for name in tables:
            (Path(staging) / name).replace(path.parent / name)
            print(path.parent / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--inference-log", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="Rebuild inner signals to measure candidate similarity")
    args = parser.parse_args()
    export(args.previous, args.report, args.inference_log, args.data_dir)
