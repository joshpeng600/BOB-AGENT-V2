#!/usr/bin/env python3
"""Derive the paired outer comparisons and cost ledger from an archived four-arm run."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.quant.benchmark_protocol import protocol_hash
from src.quant.proposal_format import FORMAT
from src.quant.search_policy import EXTRA_ARMS, design
from tools.agent_value_benchmark import ARMS, FEEDBACK, mean_available, paired_deltas, summarize_arms


def pair_row(row: dict) -> dict[str, Any]:
    without, adaptive = row["llm_no_feedback"], row["llm_adaptive"]
    delta = paired_deltas(row)[FEEDBACK]
    if delta != row["paired_deltas"][FEEDBACK]:
        raise ValueError("Recorded feedback delta disagrees with the individual runs")
    excluded = [arm for arm in ("llm_no_feedback", "llm_adaptive") if row[arm]["status"] != "completed"]
    reason = "failed: " + ", ".join(excluded) if excluded else ""
    if not excluded and without["actual_calls"] != adaptive["actual_calls"]:
        reason = "unequal calls"
    return {
        "window_id": row["window_id"], "round": row["round"], "seed": row["seed"],
        "matched": delta is not None, "exclusion": reason,
        "no_feedback_sharpe": (without["outer_blind_metrics"] or {}).get("net_sharpe"),
        "adaptive_sharpe": (adaptive["outer_blind_metrics"] or {}).get("net_sharpe"),
        "paired_sharpe_delta": delta,
        "no_feedback_calls": without["actual_calls"], "adaptive_calls": adaptive["actual_calls"],
        "no_feedback_tokens": without["total_tokens"], "adaptive_tokens": adaptive["total_tokens"],
        "usage_complete": without["usage_complete"] and adaptive["usage_complete"],
        "no_feedback_selection": without.get("selected_champion_id"),
        "adaptive_selection": adaptive.get("selected_champion_id"),
        "same_selected_strategy": (adaptive["selected_strategy"] == without["selected_strategy"]
                                   if not excluded else None),
    }


def build_tables(report: dict) -> tuple[list[dict], list[dict]]:
    spec = report["protocol"]
    rows = report["per_round"]
    if (spec["test_access"] is not False or report["test_access"] is not False
            or report["official_holdout_test_locked"] is not True or report["protocol_sha256"] != protocol_hash(spec)
            or spec["data_hash"] != report["data_hash"] or spec["arms"] != list(ARMS)):
        raise ValueError("Unverified protocol or development data")
    schedule = [(w["id"], i + 1, spec["first_seed"] + i)
                for w in spec["windows"] for i in range(spec["rounds"])]
    if not schedule or [(r["window_id"], r["round"], r["seed"]) for r in rows] != schedule:
        raise ValueError("Window or seed missing, repeated or out of order")
    for row in rows:
        for arm in ARMS:
            run = row[arm]
            calls = run["calls"]
            if (run["status"] not in ("completed", "failed")
                    or (run["outer_blind_metrics"] is None) != (run["status"] == "failed")
                    or not math.isfinite(run["wall_time_seconds"]) or run["wall_time_seconds"] < 0
                    or (arm == "rule_fixed" and calls)
                    or run["actual_calls"] != len(calls)
                    or run["retries"] != sum(c["attempt"] > 1 for c in calls)
                    or run["failed_calls"] != sum(c["status"] != "accepted" for c in calls)
                    or run["usage_complete"] is not all(c["usage_known"] for c in calls)):
                raise ValueError(f"Inconsistent run ledger for {arm}")
            for metric in ("input_tokens", "output_tokens", "total_tokens"):
                if (any(type(c[metric]) is not int or c[metric] < 0 for c in calls)
                        or run[metric] != sum(c[metric] for c in calls)):
                    raise ValueError(f"Inconsistent {metric} for {arm}")
    pairs = [pair_row(row) for row in rows]
    window_means = []
    costs = []
    for window in report["windows"]:
        key = window["id"]
        group = [r for r in rows if r["window_id"] == key]
        if any(r["rule_fixed"] != group[0]["rule_fixed"] for r in group):
            raise ValueError("Repeated fixed control changed")
        deltas = [p["paired_sharpe_delta"] for p in pairs if p["window_id"] == key and p["matched"]]
        estimate = mean_available(deltas)
        if (len(deltas) != window["matched_feedback_pairs"] or estimate != window["paired_contrasts"][FEEDBACK]
                or window["arm_summary"] != summarize_arms(group)):
            raise ValueError("Inconsistent window summary")
        window_means.append(estimate)
        for arm in ARMS:
            runs = [r[arm] for r in group if arm != "rule_fixed" or r["round"] == 1]
            cost = window["arm_summary"][arm]
            costs.append({
                "window_id": key, "arm": arm, **cost,
                "arm_seconds": round(sum(run["wall_time_seconds"] for run in runs), 4),
                "tokens_per_completed_run": (
                    round(cost["total_tokens"] / cost["completed"], 2)
                    if cost["completed"] and cost["usage_complete"] else None
                ),
            })
    if ([w["id"] for w in report["windows"]] != [w["id"] for w in spec["windows"]]
            or sum(p["matched"] for p in pairs) != report["matched_feedback_pairs"]
            or sum(v is not None for v in window_means) != report["matched_feedback_windows"]
            or mean_available(window_means) != report["causal_contrasts"][FEEDBACK]
            or summarize_arms(rows) != report["arm_summary"]):
        raise ValueError("Inconsistent study totals")
    return pairs, costs


def reconcile_transport(report: dict, log: Path) -> list[dict]:
    """Independently reconcile local HTTP receipts to each proposal, including repairs."""
    lines = log.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].endswith(" " + report["protocol"]["model"]):
        raise ValueError("Model identity does not match the frozen protocol")
    receipts = [json.loads(line) for line in lines[1:]]
    arms = ARMS[1:]
    if "search_design" in report["protocol"]:
        if report["protocol"]["search_design"] != design():
            raise ValueError("Unexpected ablation design")
        arms += EXTRA_ARMS
    calls = [(row, arm, call) for row in report["per_round"] for arm in arms for call in row[arm]["calls"]]
    if len(receipts) != len(calls):
        raise ValueError("Mismatched inference and planner call counts")
    ledger = []
    for (row, arm, call), receipt in zip(calls, receipts):
        if (set(receipt) != {"seed", "request_sha256", "response_sha256", "seconds",
                             "prompt_tokens", "completion_tokens", "total_tokens"}
                or not all(re.fullmatch(r"[0-9a-f]{64}", receipt[k]) for k in ("request_sha256", "response_sha256"))
                or not math.isfinite(receipt["seconds"]) or receipt["seconds"] < 0
                or receipt["total_tokens"] != receipt["prompt_tokens"] + receipt["completion_tokens"]
                or row["seed"] != receipt["seed"] or call["input_tokens"] != receipt["prompt_tokens"]
                or call["output_tokens"] != receipt["completion_tokens"]
                or call["total_tokens"] != receipt["total_tokens"]):
            raise ValueError("Inconsistent seed or usage in local transport receipts")
        ledger.append({
            "window_id": row["window_id"], "round": row["round"], "arm": arm, "target": call["target"],
            "attempt": call["attempt"], "status": call["status"], **receipt,
        })
    return ledger


def compare_formats(before: dict, after: dict) -> list[dict]:
    """Compare two matched schedules. Missing effects and incomplete metering stay missing."""
    if ("proposal_format" in before["protocol"]
            or protocol_hash({**before["protocol"], "proposal_format": FORMAT}) != after["protocol_sha256"]):
        raise ValueError("Expected identical effective protocols except for structured proposals")
    for report in (before, after):
        build_tables(report)
    for a, b in zip(before["per_round"], after["per_round"]):
        for key in ("status", "selected_strategy", "outer_blind_metrics"):
            if a["rule_fixed"].get(key) != b["rule_fixed"].get(key):
                raise ValueError("Fixed control changed between runs")

    def measures(summary: dict, planned: int, effect: float | None, matched: int) -> dict:
        values = {
            "planned_pairs": planned, "matched_pairs": matched,
            "pair_rate": round(matched / planned, 6), "feedback_sharpe_delta": effect,
        }
        for key in ("runs", "completed", "actual_calls", "failed_calls", "retries", "total_tokens"):
            values[key] = sum(a[key] for a in summary.values())
        if not all(a["usage_complete"] for a in summary.values()):
            values["total_tokens"] = None
        sequential = [summary[k] for k in ("llm_no_feedback", "llm_adaptive")]
        values["sequential_tokens_per_pair"] = (
            round(sum(a["total_tokens"] for a in sequential) / matched, 2)
            if matched and all(a["usage_complete"] for a in sequential) else None
        )
        for arm in ARMS:
            values[arm + "_completed"] = summary[arm]["completed"]
            values[arm + "_tokens"] = summary[arm]["total_tokens"] if summary[arm]["usage_complete"] else None
        return values

    def groups(report):
        yield ("all", measures(report["arm_summary"], len(report["per_round"]),
                               report["causal_contrasts"][FEEDBACK], report["matched_feedback_pairs"]))
        for w in report["windows"]:
            yield (w["id"], measures(w["arm_summary"], report["protocol"]["rounds"],
                                     w["paired_contrasts"][FEEDBACK], w["matched_feedback_pairs"]))

    rows = []
    for (window, old), (_, new) in zip(groups(before), groups(after)):
        for key, x in old.items():
            y = new[key]
            rows.append({
                "window_id": window, "metric": key, "before": x, "after": y,
                "change": round(y - x, 6) if x is not None and y is not None else None,
                "before_protocol_sha256": before["protocol_sha256"],
            })
    return rows


def export_tables(path: Path, log: Path | None = None, compare_with: Path | None = None) -> None:
    report = json.loads(path.read_text(encoding="utf-8"))
    pairs, costs = build_tables(report)
    tables = {"paired_windows.csv": pairs, "arm_costs.csv": costs}
    if compare_with:
        tables["before_after.csv"] = compare_formats(json.loads(compare_with.read_text(encoding="utf-8")), report)
    if log:
        tables["inference_receipts.csv"] = reconcile_transport(report, log)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        for name, rows in tables.items():
            if not rows:
                raise ValueError(f"No records for {name}")
            with (Path(temp) / name).open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=[*rows[0], "protocol_sha256"])
                writer.writeheader()
                writer.writerows({**row, "protocol_sha256": report["protocol_sha256"]} for row in rows)
        for name in tables:
            (Path(temp) / name).replace(path.parent / name)
            print(path.parent / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--inference-log", type=Path)
    parser.add_argument("--compare-with", type=Path, help="Original unstructured report on the same schedule")
    args = parser.parse_args()
    export_tables(args.report, args.inference_log, args.compare_with)
