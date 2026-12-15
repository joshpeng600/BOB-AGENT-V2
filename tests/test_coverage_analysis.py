"""Audit costs and matched contrasts, including partial and unbalanced studies."""
from __future__ import annotations

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.quant.benchmark_protocol import protocol_hash
from src.quant.search_policy import EXTRA_ARMS
from tools import agent_value_benchmark as study
from tools.coverage_analysis import (
    ablation_rows, check_studies, export, mean_absolute_correlation, summarize_contrasts,
)


ROOT = Path(__file__).resolve().parents[1]


class CoverageAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = json.loads((ROOT / "configs/benchmarks/agent_value_v2.json").read_text())
        spec["windows"] = spec["windows"][:1]
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "spec.json"
            plan.write_text(json.dumps(spec))
            options = dict(protocol_path=plan, synthetic=True, mock_llm=True, rounds=1, budget=3,
                           persist_outputs=False, structured=True)
            cls.before = study.run_agent_value_benchmark(ROOT, **options)
            cls.after = study.run_agent_value_benchmark(ROOT, diverse_study=True, **options)

    def test_export_reconciles_every_arm_and_preserves_four_arm_totals(self):
        report = self.after
        receipts = ["Ready local " + report["protocol"]["model"]]
        for row in report["per_round"]:
            for arm in study.ARMS[1:] + EXTRA_ARMS:
                for c in row[arm]["calls"]:
                    receipts.append(json.dumps(dict(seed=row["seed"], seconds=1.0, request_sha256="a"*64,
                                                    response_sha256="b"*64, prompt_tokens=c["input_tokens"],
                                                    completion_tokens=c["output_tokens"], total_tokens=c["total_tokens"])))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            previous, source, log = (folder / p for p in ("before.json", "after.json", "receipts.log"))
            previous.write_text(json.dumps(self.before))
            source.write_text(json.dumps(report))
            log.write_text("\n".join(receipts))
            export(previous, source, log)

            def read(name):
                with (folder / name).open() as stream:
                    return list(csv.DictReader(stream))
            self.assertEqual(len(read("week_comparison.csv")), 4)
            self.assertEqual(len(read("inference_receipts.csv")), 9)
            self.assertEqual(sum(int(r["actual_calls"]) for r in read("arm_costs.csv")), 5)
            self.assertEqual(len(read("ablation_pairs.csv")), 3)
            traces = read("feedback_trace.csv")
            self.assertEqual(len(traces), 3)
            self.assertTrue(all(t["source"] == "qexp_001" and t["experiment_id"] == "qexp_002" for t in traces))
            self.assertTrue(all(json.loads(t["proposal"])["kind"] == "weighted_blend" for t in traces))
            log.write_text("\n".join(receipts[:-1]))
            with self.assertRaisesRegex(ValueError, "call counts"):
                export(previous, source, log)

    def test_reject_modified_feedback_trace_controls_or_protocol(self):
        for key, value in (("actual_calls", 999), ("selected_champion_id", "qexp_999")):
            altered = copy.deepcopy(self.after)
            altered["per_round"][0]["without_dedup"][key] = value
            with self.assertRaises(ValueError):
                check_studies(self.before, altered)
        altered = copy.deepcopy(self.after)
        altered["per_round"][0]["without_structure"]["iterations"][2]["feedback_test"]["reference"] = 999
        with self.assertRaisesRegex(ValueError, "Feedback trace"):
            check_studies(self.before, altered)
        altered = copy.deepcopy(self.after)
        altered["protocol"]["search_design"]["arms"]["without_dedup"]["feedback"] = False
        altered["protocol_sha256"] = protocol_hash(altered["protocol"])
        with self.assertRaisesRegex(ValueError, "only change"):
            check_studies(self.before, altered)

    def test_failed_and_unequal_calls_have_costs_without_an_effect(self):
        partial = copy.deepcopy(self.after)
        row = partial["per_round"][0]
        row["without_dedup"]["status"] = "failed"
        row["without_dedup"]["outer_blind_metrics"] = None
        row["without_structure"]["actual_calls"] += 1
        rows = ablation_rows(partial)
        self.assertEqual([r["exclusion"] for r in rows], ["unequal_calls", "failed", ""])
        summaries = {r["mechanism"]: r for r in summarize_contrasts(rows) if r["window_id"] == "all"}
        self.assertEqual(summaries["feedback"]["on_minus_off"], self.after["causal_contrasts"][study.FEEDBACK])
        for feature in ("dedup", "structured"):
            self.assertIsNone(summaries[feature]["on_minus_off"])
            self.assertGreater(summaries[feature]["off_tokens"], 0)

    def test_window_weighting_and_signal_diagnostic(self):
        rows = [dict(r, on_minus_off=0) for r in ablation_rows(self.after)]
        more = [dict(r, seed=18) for r in rows] + [dict(r, window_id="B", on_minus_off=2) for r in rows]
        for r in summarize_contrasts(rows + more):
            if r["window_id"] == "all":
                self.assertEqual(r["on_minus_off"], 1)
        x = np.array([[1, 2, 3, np.nan], [2, 2, 2, 2]], dtype=float)
        self.assertAlmostEqual(mean_absolute_correlation(x, -x), 1)
        self.assertIsNone(mean_absolute_correlation(np.zeros_like(x), x))
