"""Unit and end-to-end tests for the three scientific mechanism & attribution studies:
  1. BPR-1 vs BPR-4 mean vs InfoNCE-4 (K=1 T=1 equivalence + hard-negative stratification)
  2. Quant 2x2 Signal vs Portfolio/Risk Shapley attribution
  3. Four-arm agent benchmark with a sequential no-feedback control
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.quant.planner import LLMOneShotPlanner
from tools.agent_value_benchmark import run_agent_value_benchmark
from tools.bpr_infonce_mechanism_study import (
    run_bpr_infonce_mechanism_study,
    verify_k1_t1_equivalence,
)
from tools.quant_attribution_study import run_quant_attribution_2x2


REPO_ROOT = Path(__file__).resolve().parents[1]


class ScientificStudiesTests(unittest.TestCase):
    def test_study1_k1_t1_equivalence_and_3group_mechanism_ablation(self):
        equiv = verify_k1_t1_equivalence(seed=42)
        self.assertTrue(equiv["all_passed"])
        for mode in ("dense", "sparse"):
            self.assertLess(equiv["modes"][mode]["loss_abs_diff"], 1e-7)
            self.assertLess(equiv["modes"][mode]["max_param_abs_diff"], 1e-5)

        report = run_bpr_infonce_mechanism_study(
            REPO_ROOT,
            synthetic=True,
            seeds=[0],
            k_negatives=4,
            epochs=6,
            persist_outputs=False,
        )
        self.assertFalse(report["test_access"])
        self.assertTrue(report["equivalence_self_check_k1_t1"]["all_passed"])
        self.assertGreater(report["stratification"]["hard_negative_users"], 50)
        self.assertGreater(report["stratification"]["easy_negative_users"], 50)
        for grp in ("A_bpr_1", "B_bpr_k_mean", "C_infonce_k_t1"):
            self.assertIn(grp, report["group_summary"])
        self.assertIn("A_to_B_more_negatives_same_step", report["mechanism_decomposition"])
        self.assertIn("B_to_C_joint_competition_hard_users", report["mechanism_decomposition"])

    def test_study2_quant_2x2_shapley_attribution_is_exact_additive(self):
        report = run_quant_attribution_2x2(
            REPO_ROOT,
            synthetic=True,
            synthetic_seed=42,
            persist_outputs=False,
        )
        self.assertFalse(report["test_access"])
        self.assertTrue(report["protected_quant_files"]["all_ok"])
        self.assertEqual(set(report["cells"].keys()), {"S0_P0", "S0_P1", "S1_P0", "S1_P1"})
        for cell in report["cells"].values():
            self.assertTrue(cell["canary_passed"])
        for metric in ("net_sharpe", "gross_sharpe", "rank_ic", "max_drawdown", "daily_turnover"):
            dec = report["attribution"][metric]
            reconstructed = dec["signal_shapley_contribution"] + dec["portfolio_shapley_contribution"]
            self.assertAlmostEqual(reconstructed, dec["total_delta"], places=4)

    def test_archived_rule_replay_and_attribution_share_inputs_and_endpoints(self):
        reports = REPO_ROOT / "reports"
        campaign = json.loads((reports / "quant_campaign_summary.json").read_text())
        study = json.loads((reports / "quant_attribution_2x2.json").read_text())
        for key in ("data_hash", "commit_sha", "maximum_development_date", "transaction_cost_bps",
                    "protected_quant_files", "test_access"):
            self.assertEqual(campaign[key], study[key], key)
        self.assertEqual(campaign["planner_mode"], "rule")
        self.assertFalse(study["test_access"])
        self.assertEqual(len(campaign["experiments"]), 8)
        blocked = [r for r in campaign["experiments"] if not r["canary_passed"]]
        self.assertEqual([r["experiment_id"] for r in blocked], ["qexp_003"])
        self.assertIsNone(blocked[0]["net_sharpe"])
        for key, cell in (("baseline", "S0_P0"), ("champion", "S1_P1")):
            self.assertEqual(campaign[key]["net_sharpe"], study["cells"][cell]["net_sharpe"])
            days = sum(f["eval_days"] for f in campaign["folds"]) - 1
            self.assertEqual(len(campaign[key]["equity_curve"]), days)
            self.assertEqual(sum(f["n_days"] for f in study["cells"][cell]["per_fold"]), days)
        net = study["attribution"]["net_sharpe"]
        self.assertAlmostEqual(net["signal_shapley_contribution"] + net["portfolio_shapley_contribution"],
                               campaign["champion"]["net_sharpe_vs_baseline"], places=5)

    def test_study3_oneshot_planner_and_four_arm_agent_value_benchmark(self):
        calls = {"n": 0}
        baseline_rec = {
            "experiment_id": "qexp_000",
            "name": "baseline_mom_20d",
            "metrics": {"net_sharpe": -2.0, "rank_ic": -0.01, "max_drawdown": 0.19, "daily_turnover": 0.38},
            "strategy": {"kind": "single_factor", "factor": "mom_20d", "ema_span": 1, "rebalance_buffer": 0.0, "weighting_mode": "equal"},
        }

        def _fake_oneshot(_prompt: str) -> tuple[str, dict[str, int]]:
            calls["n"] += 1
            if calls["n"] == 1:
                # Duplicate strategy forces retry
                return (
                    json.dumps(
                        {
                            "proposals": [
                                {
                                    "name": "p1",
                                    "single_change": "a",
                                    "hypothesis": "h",
                                    "strategy": baseline_rec["strategy"],
                                }
                            ]
                        }
                    ),
                    {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
                )
            return (
                json.dumps(
                    {
                        "proposals": [
                            {
                                "name": "os_p1",
                                "single_change": "12m mom",
                                "hypothesis": "long trend",
                                "strategy": {"kind": "single_factor", "factor": "mom_252d_skip21", "ema_span": 8, "rebalance_buffer": 0.3, "weighting_mode": "inv_vol"},
                            },
                            {
                                "name": "os_p2",
                                "single_change": "crash mom",
                                "hypothesis": "regime protection",
                                "strategy": {"kind": "single_factor", "factor": "crash_protected_mom_12m", "ema_span": 10, "rebalance_buffer": 0.35, "weighting_mode": "inv_vol"},
                            },
                        ]
                    }
                ),
                {"input_tokens": 120, "output_tokens": 90, "total_tokens": 210},
            )

        planner = LLMOneShotPlanner(backend_name="mock", invoker=_fake_oneshot, max_retries=2)
        plan, tel = planner.propose_plan(eda={"n_assets": 16}, baseline_record=baseline_rec, n_proposals=2)
        self.assertEqual(len(plan), 2)
        self.assertEqual(tel["attempts"], 2)
        self.assertEqual(tel["total_tokens"], 360)

        bench = run_agent_value_benchmark(
            REPO_ROOT,
            synthetic=True,
            rounds=1,
            budget=5,
            mock_llm=True,
            persist_outputs=False,
        )
        self.assertFalse(bench["test_access"])
        self.assertTrue(bench["official_holdout_test_locked"])
        self.assertEqual(set(bench["arm_summary"].keys()), {"rule_fixed", "llm_oneshot", "llm_no_feedback", "llm_adaptive"})
        self.assertEqual(bench["status"], "completed")
        self.assertEqual(bench["matched_feedback_windows"], 3)
        self.assertEqual(bench["matched_feedback_pairs"], 3)
        for row in bench["per_round"]:
            self.assertEqual(row["rule_fixed"]["canary_blocks"], 1)
            self.assertEqual(row["llm_oneshot"]["actual_calls"], 1)
            for arm in ("llm_adaptive", "llm_no_feedback"):
                self.assertEqual(row[arm]["budget_used"], 5)
                self.assertEqual(row[arm]["actual_calls"], 4)
                self.assertEqual(row[arm]["total_tokens"], 4 * 560)
            self.assertEqual(row["paired_deltas"]["adaptive_minus_no_feedback_blind_sharpe"], 0.0)
        for key in (
            "oneshot_minus_rule_blind_sharpe",
            "adaptive_minus_oneshot_blind_sharpe",
            "adaptive_minus_rule_blind_sharpe",
            "adaptive_minus_no_feedback_blind_sharpe",
        ):
            self.assertIn(key, bench["causal_contrasts"])


if __name__ == "__main__":
    unittest.main()
