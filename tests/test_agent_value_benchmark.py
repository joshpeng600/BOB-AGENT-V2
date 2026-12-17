"""Regression checks for feedback isolation, temporal boundaries and cost accounting."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.quant.benchmark_protocol import load_protocol, protocol_hash
from src.quant.planner import LLMQuantStrategist, PlannerBudgetError, PlannerLimits, build_strategist_prompt
from tools import agent_value_benchmark as study
from tools.control_tower import _load_feedback_study
from tools.orchestrator.constants import CycleError


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/benchmarks/agent_value_v2.json"
CONTRACT = json.loads((ROOT / "governance/quant_task_contract.json").read_text(encoding="utf-8"))


class AgentBenchmarkTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.config = self.directory / "protocol.json"
        self.spec = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.spec["windows"] = self.spec["windows"][:1]
        self.spec["rounds"] = 1
        self.spec["budget"]["experiments"] = 3

    def run_study(self, **options):
        self.config.write_text(json.dumps(self.spec), encoding="utf-8")
        return study.run_agent_value_benchmark(
            ROOT, synthetic=True, mock_llm=True, protocol_path=self.config,
            output_dir=self.directory / "artifacts/agent_value", **options,
        )

    def test_protocol_rejects_overlapping_reversed_and_holdout_windows_and_invalid_budgets(self):
        original = json.loads(CONFIG.read_text(encoding="utf-8"))
        for path, value in (
            (("windows", 1, "outer", 0), "2023-06-30"),
            (("windows", 0, "inner", 1), "2023-01-03"),
            (("windows", 2, "outer", 1), "2024-07-01"),
            (("windows", 1, "id"), "2023-H1"),
            (("budget", "max_calls"), 1),
            (("budget", "max_total_tokens"), 0),
            (("budget", "experiments"), 9),
            (("rounds",), False),
            (("test_access",), True),
        ):
            with self.subTest(path=path):
                spec = json.loads(json.dumps(original))
                node = spec
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                self.config.write_text(json.dumps(spec), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_protocol(self.config, CONTRACT, plan_size=8)

    def test_hash_mismatch_and_missing_market_dates_stop_before_planning(self):
        with patch.object(study, "_run_window") as search:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.run_study(expected_protocol_sha256="a" * 64)
            self.spec["synthetic"]["n_days"] = 1340
            with self.assertRaisesRegex(ValueError, "incomplete"):
                self.run_study()
            search.assert_not_called()

    def test_sequential_control_hides_all_post_baseline_results_even_during_repair(self):
        baseline = {
            **study.DEFAULT_RESEARCH_PLAN[0], "decision": "BASELINE", "canary_audit": {"passed": True},
            "metrics": {"net_sharpe": -0.5},
        }
        candidate = {
            **study.DEFAULT_RESEARCH_PLAN[1], "decision": "KEEP", "canary_audit": {"passed": True},
            "metrics": {"net_sharpe": 9.87654}, "reflection": "private observation",
        }

        def prompt(arm, history):
            return build_strategist_prompt(
                eda={}, history=study._planner_history(arm, history), experiment_id="qexp_002",
                repair_error="duplicate strategy",
            )

        self.assertEqual(prompt("llm_no_feedback", [baseline]), prompt("llm_adaptive", [baseline]))
        blind = prompt("llm_no_feedback", [baseline, candidate])
        adaptive = prompt("llm_adaptive", [baseline, candidate])
        for text in ("KEEP", "9.87654", "private observation"):
            self.assertNotIn(text, blind)
            self.assertIn(text, adaptive)
        history = json.loads(blind.split("Recent iteration history: ")[1].splitlines()[0])
        self.assertEqual(set(history[1]), {"experiment_id", "strategy"})
        self.assertEqual(history[0]["net_sharpe"], -0.5)
        self.assertEqual(history[1]["strategy"]["factor"], "rev_5d")

    def test_selection_for_every_seed_finishes_before_outer_scoring(self):
        self.spec["rounds"] = 2
        original = study._evaluate_candidate_on_folds
        outer_started = False
        proposals = []
        make_planner = study._make_planner

        def planner(arm, root, protocol, seed):
            self.assertFalse(outer_started)
            proposals.append((arm, seed))
            return make_planner(arm, root, protocol, seed)

        def evaluate(panel, strategy, folds, **kwargs):
            nonlocal outer_started
            self.assertEqual(panel.dates[-1], folds[-1]["eval_end_date"])
            self.assertEqual(panel.close.shape[0], len(panel.dates))
            if panel.dates[-1] >= "2023-01-01":
                outer_started = True
                self.assertEqual(len(proposals), 6)
            else:
                self.assertFalse(outer_started)
            return original(panel, strategy, folds, **kwargs)

        with patch.object(study, "_make_planner", side_effect=planner), \
                patch.object(study, "_evaluate_candidate_on_folds", side_effect=evaluate):
            report = self.run_study(persist_outputs=False)
        self.assertTrue(outer_started)
        self.assertEqual(report["matched_feedback_windows"], 1)
        self.assertEqual(report["matched_feedback_pairs"], 2)
        self.assertEqual(report["arm_summary"]["rule_fixed"]["runs"], 1)
        self.assertEqual([seed for _, seed in proposals], [17, 17, 17, 18, 18, 18])
        self.assertEqual(report["protocol_sha256"], protocol_hash(report["protocol"]))

    def test_failed_plan_and_repaired_step_are_metered_and_excluded_from_unmatched_pairs(self):
        original = study._make_planner

        def make(arm, root, protocol, seed):
            planner = original(arm, root, protocol, seed)
            valid = planner._invoker
            invalid = ("invalid", {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10})
            if arm == "llm_oneshot":
                planner._invoker = lambda _: invalid
            if arm == "llm_adaptive":
                planner._invoker = lambda prompt: invalid if len(planner.call_log) == 1 else valid(prompt)
            return planner

        with patch.object(study, "_make_planner", side_effect=make):
            report = self.run_study()
        self.assertEqual(report["status"], "partial")
        row = report["per_round"][0]
        failed = row["llm_oneshot"]
        self.assertEqual((failed["actual_calls"], failed["failed_calls"], failed["retries"]), (3, 3, 2))
        self.assertEqual(failed["total_tokens"], 30)
        self.assertIsNone(failed["outer_blind_metrics"])
        self.assertIsNone(report["arm_summary"]["llm_oneshot"]["outer_blind_net_sharpe_mean"])
        repaired = row["llm_adaptive"]
        self.assertEqual((repaired["actual_calls"], repaired["failed_calls"], repaired["retries"]), (3, 1, 1))
        self.assertEqual(repaired["total_tokens"], 1130)
        self.assertEqual(repaired["status"], "completed")
        self.assertIsNone(report["causal_contrasts"][study.FEEDBACK])
        self.assertEqual(report["matched_feedback_pairs"], 0)
        output = Path(report["output_dir"])
        with (output / "results.csv").open(encoding="utf-8") as stream:
            rows = {r["arm"]: r for r in csv.DictReader(stream)}
        self.assertEqual(set(rows), set(study.ARMS))
        self.assertEqual(rows["llm_oneshot"]["total_tokens"], "30")
        self.assertEqual(rows["llm_oneshot"]["outer_net_sharpe"], "")
        self.assertEqual(rows["llm_adaptive"]["retries"], "1")
        self.assertEqual(json.loads((output / "report.json").read_text())["protocol"], report["protocol"])
        dashboard = _load_feedback_study(self.directory)
        self.assertEqual(dashboard["groups"][0]["arms"]["llm_oneshot"]["failed"], 1)
        self.assertIsNone(dashboard["groups"][1]["delta"])
        report["causal_contrasts"][study.FEEDBACK] = 3.0
        (output / "report.json").write_text(json.dumps(report), encoding="utf-8")
        self.assertIn("error", _load_feedback_study(self.directory))

    def test_call_and_token_limits_stop_repairs_and_retain_invalid_usage(self):
        for calls, tokens, usage, error in (
            (1, 200, {"total_tokens": 10}, "max_calls"),
            (3, 10, {"total_tokens": 10}, "max_total_tokens"),
            (3, 10, {"total_tokens": 11}, "max_total_tokens"),
            (3, 100, {"output_tokens": 51}, "max_output_tokens"),
            (3, 200, {}, "missing token"),
        ):
            with self.subTest(error=error, usage=usage):
                planner = LLMQuantStrategist(
                    invoker=lambda _: ("invalid", usage), limits=PlannerLimits(calls, tokens, 50),
                )
                with self.assertRaisesRegex(PlannerBudgetError, error):
                    planner.propose(eda={}, history=[], experiment_id="qexp_001")
                self.assertEqual(len(planner.call_log), 1)
                self.assertEqual(planner.tokens_used, max(usage.values(), default=0))

    def test_unavailable_backend_does_not_become_a_zero_cost_success(self):
        def fail(_prompt):
            raise CycleError("response body should stay private")

        planner = LLMQuantStrategist(invoker=fail, limits=PlannerLimits(3, 300, 100))
        with self.assertRaises(CycleError):
            planner.propose(eda={}, history=[], experiment_id="qexp_001")
        self.assertEqual(len(planner.call_log), 1)
        self.assertFalse(planner.call_log[0]["usage_known"])
        self.assertEqual(planner.call_log[0]["status"], "backend_error")
        self.assertNotIn("private", json.dumps(planner.call_log))
