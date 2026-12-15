"""Audit paired feedback estimates and cost accounting independently of any market data."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.quant.benchmark_protocol import protocol_hash
from tools.agent_value_benchmark import ARMS, FEEDBACK, paired_deltas, summarize_arms
from src.quant.proposal_format import FORMAT
from tools.feedback_tables import build_tables, compare_formats, export_tables, reconcile_transport


def arm(name, sharpe, n_calls, failed=False):
    calls = [
        {"target": "qexp_001", "attempt": i + 1, "status": "invalid_proposal" if failed or i == 0 and n_calls > 1 else "accepted",
         "input_tokens": 8, "output_tokens": 2, "total_tokens": 10, "usage_known": True}
        for i in range(n_calls)
    ]
    return {
        "status": "failed" if failed else "completed", "calls": calls,
        "outer_blind_metrics": None if failed else {"net_sharpe": sharpe, "rank_ic": 0.0, "max_drawdown": 0.02},
        "actual_calls": n_calls, "failed_calls": sum(c["status"] != "accepted" for c in calls),
        "retries": max(n_calls - 1, 0), "input_tokens": 8 * n_calls, "output_tokens": 2 * n_calls,
        "total_tokens": 10 * n_calls, "wall_time_seconds": 1.0, "usage_complete": True, "canary_blocks": 0,
        "budget_used": 1 if failed else 2, "scored_trials": 1 if failed else 2, "false_promotion": None,
        "selected_strategy": {"kind": name}, "selected_champion_id": "qexp_000",
    }


def fixture():
    protocol = {"test_access": False, "data_hash": "data", "model": "local", "arms": list(ARMS),
                "rounds": 2, "first_seed": 17, "windows": [{"id": "A"}, {"id": "B"}]}
    rows, windows = [], []
    for key in ("A", "B"):
        for i in range(2):
            row = {"window_id": key, "round": i + 1, "seed": 17 + i,
                   "rule_fixed": arm("fixed", -1, 0), "llm_oneshot": arm("plan", 0, 1, failed=i == 1),
                   "llm_no_feedback": arm("blind", 1, 1),
                   "llm_adaptive": arm("adaptive", 1 if key == "A" else 3, 2 if key == "B" and i else 1)}
            row["paired_deltas"] = paired_deltas(row)
            rows.append(row)
        windows.append({"id": key, "matched_feedback_pairs": 2 if key == "A" else 1,
                        "paired_contrasts": {FEEDBACK: 0 if key == "A" else 2},
                        "arm_summary": summarize_arms(rows[-2:])})
    return {"protocol": protocol, "test_access": False, "official_holdout_test_locked": True,
            "data_hash": "data", "protocol_sha256": protocol_hash(protocol), "per_round": rows,
            "windows": windows, "arm_summary": summarize_arms(rows), "causal_contrasts": {FEEDBACK: 1.0},
            "matched_feedback_windows": 2, "matched_feedback_pairs": 3}


class FeedbackTableTests(unittest.TestCase):
    def test_comparison_never_substitutes_zero_for_an_unidentified_effect(self):
        before, after = fixture(), fixture()
        after["protocol"]["proposal_format"] = FORMAT
        after["protocol_sha256"] = protocol_hash(after["protocol"])
        for row in before["per_round"]:
            row["llm_no_feedback"] = arm("blind", None, 2, failed=True)
            row["paired_deltas"] = paired_deltas(row)
        for i, window in enumerate(before["windows"]):
            window.update(matched_feedback_pairs=0, paired_contrasts={FEEDBACK: None},
                          arm_summary=summarize_arms(before["per_round"][i*2:i*2+2]))
        before.update(matched_feedback_windows=0, matched_feedback_pairs=0,
                      causal_contrasts={FEEDBACK: None}, arm_summary=summarize_arms(before["per_round"]))
        rows = {(x["window_id"], x["metric"]): x for x in compare_formats(before, after)}
        self.assertEqual(rows["all", "pair_rate"]["change"], 0.75)
        self.assertEqual(rows["B", "matched_pairs"]["after"], 1)
        self.assertIsNone(rows["all", "feedback_sharpe_delta"]["change"])
        self.assertIsNone(rows["all", "sequential_tokens_per_pair"]["before"])
        self.assertEqual(rows["all", "sequential_tokens_per_pair"]["after"], 30)

    def test_comparison_rejects_protocol_or_fixed_control_drift(self):
        before, after = fixture(), fixture()
        after["protocol"].update(proposal_format=FORMAT, model="different")
        after["protocol_sha256"] = protocol_hash(after["protocol"])
        with self.assertRaisesRegex(ValueError, "identical effective protocols"):
            compare_formats(before, after)
        after["protocol"]["model"] = "local"
        after["protocol_sha256"] = protocol_hash(after["protocol"])
        for row in after["per_round"]:
            row["rule_fixed"]["selected_strategy"]["kind"] = "different"
        with self.assertRaisesRegex(ValueError, "Fixed control"):
            compare_formats(before, after)

    def test_keep_exclusions_and_costs_and_weight_windows_equally(self):
        report = fixture()
        pairs, costs = build_tables(report)
        self.assertEqual([p["paired_sharpe_delta"] for p in pairs], [0, 0, 2, None])
        self.assertEqual(pairs[-1]["exclusion"], "unequal calls")
        self.assertEqual(len(costs), 8)
        self.assertEqual(costs[0]["runs"], 1)
        self.assertEqual(costs[1]["failed"], 1)
        self.assertEqual(costs[1]["tokens_per_completed_run"], 20)
        report["causal_contrasts"][FEEDBACK] = 2 / 3
        with self.assertRaisesRegex(ValueError, "study totals"):
            build_tables(report)

    def test_no_matched_pairs_produce_no_estimate_and_keep_failed_costs(self):
        report = fixture()
        for row in report["per_round"]:
            row["llm_adaptive"] = arm("adaptive", None, 2, failed=True)
            row["paired_deltas"] = paired_deltas(row)
        for i, window in enumerate(report["windows"]):
            window.update(matched_feedback_pairs=0, paired_contrasts={FEEDBACK: None},
                          arm_summary=summarize_arms(report["per_round"][i*2:i*2+2]))
        report.update(matched_feedback_windows=0, matched_feedback_pairs=0,
                      causal_contrasts={FEEDBACK: None}, arm_summary=summarize_arms(report["per_round"]))
        pairs, costs = build_tables(report)
        self.assertTrue(all(p["paired_sharpe_delta"] is None and p["exclusion"] for p in pairs))
        self.assertEqual(costs[-1]["total_tokens"], 40)
        self.assertIsNone(costs[-1]["tokens_per_completed_run"])

    def test_reject_missing_seed_tampering_and_incorrect_transport_receipts(self):
        report = fixture()
        report["per_round"][1]["seed"] = 17
        with self.assertRaisesRegex(ValueError, "seed"):
            build_tables(report)
        report = fixture()
        report["per_round"][0]["llm_oneshot"]["calls"][0]["total_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "total_tokens"):
            build_tables(report)
        report = fixture()
        receipts = [json.dumps({"seed": r["seed"], "prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10,
                                "request_sha256": "a"*64, "response_sha256": "b"*64, "seconds": 1.2})
                    for r in report["per_round"] for name in ARMS[1:] for _ in r[name]["calls"]]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "report.json"
            source.write_text(json.dumps(report))
            log = root / "inference.log"
            log.write_text("\n".join(["Ready local", *receipts]))
            export_tables(source, log)
            with (root / "inference_receipts.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 13)
            log.write_text("\n".join(["Ready local", *receipts]).replace('"seed": 17', '"seed": 18', 1))
            with self.assertRaisesRegex(ValueError, "seed or usage"):
                reconcile_transport(report, log)
            log.write_text("\n".join(["Ready local", *receipts[:-1]]))
            with self.assertRaisesRegex(ValueError, "mismatched|Mismatched"):
                reconcile_transport(report, log)
