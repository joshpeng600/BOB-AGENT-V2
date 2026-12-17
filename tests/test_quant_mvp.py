"""Unit and end-to-end tests for BOB-Quant anti-leakage cross-sectional alpha engine."""
from __future__ import annotations

import csv
import http.client
import json
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from pathlib import Path

from src.quant.canary import run_lookahead_canary_audit
from src.quant.data import (
    generate_synthetic_market_panel,
    load_market_panel,
    walk_forward_fold_slices,
)
from src.quant.evaluator import evaluate_quant_gate, evaluate_signal, evaluate_walk_forward
from src.quant.factors import (
    REGISTERED_FACTORS,
    build_strategy_signal,
    compute_ema_smoothed_signal,
    compute_factor,
)
from tools.control_tower import collect_overview, create_control_tower_server
from tools.orchestrator.task_plugin import get_task_adapter, list_task_adapters
from tools.quant_research_loop import run_quant_campaign


REPO_ROOT = Path(__file__).resolve().parents[1]


class QuantMvpTests(unittest.TestCase):
    def test_quant_task_contract_and_adapter_registration(self):
        contract = json.loads(
            (REPO_ROOT / "governance" / "quant_task_contract.json").read_text(encoding="utf-8")
        )
        self.assertEqual(contract["task_id"], "quant_cross_sectional_alpha")
        self.assertEqual(contract["evaluation_split"], "valid")
        self.assertFalse(contract["test_access_allowed"])
        self.assertEqual(contract["execution_lag_days"], 1)
        self.assertEqual(contract["transaction_cost_bps"], 10.0)
        self.assertGreaterEqual(len(contract["universe"]), 20)

        adapters = list_task_adapters()
        self.assertIn("kuairand_within_user_ranking", adapters)
        self.assertIn("quant_cross_sectional_alpha", adapters)
        self.assertIn("tabular_binary_auc", adapters)
        self.assertEqual(
            get_task_adapter("quant_cross_sectional_alpha").adapter_id,
            "quant_cross_sectional_alpha",
        )

    def test_canary_passes_all_causal_factors_and_blocks_leaky_factor(self):
        panel = generate_synthetic_market_panel(n_days=360, n_assets=10, seed=7)
        for name in REGISTERED_FACTORS:
            if name == "leaky_future_return":
                continue
            audit = run_lookahead_canary_audit(
                panel,
                lambda p, n=name: compute_ema_smoothed_signal(compute_factor(p, n), span=5),
                probe_indices=[120, 220, 300],
            )
            self.assertTrue(audit["passed"], f"causal factor {name} unexpectedly failed canary: {audit}")
            self.assertEqual(audit["reason"], "CAUSALITY_VERIFIED")

        leaky_audit = run_lookahead_canary_audit(
            panel,
            lambda p: compute_factor(p, "leaky_future_return"),
            probe_indices=[120, 220, 300],
        )
        self.assertFalse(leaky_audit["passed"])
        self.assertIn("LOOKAHEAD_BIAS_DETECTED", leaky_audit["reason"])

    def test_walk_forward_ridge_passes_oos_canary(self):
        panel = generate_synthetic_market_panel(n_days=420, n_assets=12, seed=11)
        train_end = 280
        spec = {
            "kind": "walk_forward_ridge",
            "factors": ["mom_20d", "vol_scaled_mom_20d", "low_vol_20d"],
            "ridge_alpha": 25.0,
            "horizon": 5,
            "ema_span": 5,
        }
        audit = run_lookahead_canary_audit(
            panel,
            lambda p: build_strategy_signal(p, spec, train_end_idx=train_end)[0],
            probe_indices=[train_end, 330, 380],
        )
        self.assertTrue(audit["passed"], f"walk_forward_ridge failed OOS canary: {audit}")

    def test_evaluator_transaction_cost_and_turnover_buffer(self):
        panel = generate_synthetic_market_panel(n_days=320, n_assets=12, seed=19)
        sig = compute_factor(panel, "mom_20d")
        zero_cost = evaluate_signal(
            panel, sig, eval_start_idx=60, eval_end_idx=300, transaction_cost_bps=0.0
        )
        high_cost = evaluate_signal(
            panel, sig, eval_start_idx=60, eval_end_idx=300, transaction_cost_bps=25.0
        )
        buffered = evaluate_signal(
            panel,
            compute_ema_smoothed_signal(sig, span=10),
            eval_start_idx=60,
            eval_end_idx=300,
            transaction_cost_bps=10.0,
            rebalance_buffer=0.35,
        )
        self.assertGreater(zero_cost["net_sharpe"], high_cost["net_sharpe"])
        self.assertLess(buffered["daily_turnover"], zero_cost["daily_turnover"])

    def test_load_market_panel_enforces_max_date_and_manifest_sha256(self):
        panel = generate_synthetic_market_panel(n_days=160, n_assets=5, seed=3, start_date="2023-01-02")
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            for j, sym in enumerate(panel.symbols):
                with (data_dir / f"{sym}.csv").open("w", encoding="utf-8", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["date", "open", "high", "low", "close", "adj_close", "volume"])
                    for i, dt in enumerate(panel.dates):
                        w.writerow(
                            [
                                dt,
                                panel.open_[i, j],
                                panel.high[i, j],
                                panel.low[i, j],
                                panel.close[i, j],
                                panel.close[i, j],
                                panel.volume[i, j],
                            ]
                        )
            cutoff = panel.dates[130]
            loaded = load_market_panel(data_dir, max_date=cutoff, allow_test=False)
            self.assertLessEqual(loaded.dates[-1], cutoff)
            self.assertEqual(loaded.n_days, 131)

            # Corrupt manifest SHA-256 must fail closed
            (data_dir / "dataset_manifest.json").write_text(
                json.dumps({"files": {f"{panel.symbols[0]}.csv": {"sha256": "0" * 64}}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_market_panel(data_dir, max_date=cutoff, allow_test=False)

    def test_quant_gate_rejects_failed_canary_even_with_high_sharpe(self):
        base = {"net_sharpe": 0.2, "per_fold": [{"net_sharpe": 0.2}, {"net_sharpe": 0.2}]}
        cand = {
            "net_sharpe": 4.5,
            "rank_ic": 0.4,
            "max_drawdown": 0.02,
            "daily_turnover": 0.1,
            "per_fold": [{"net_sharpe": 4.5}, {"net_sharpe": 4.5}],
        }
        res = evaluate_quant_gate(
            base,
            cand,
            {"passed": False, "reason": "LOOKAHEAD_BIAS_DETECTED"},
            {"require_canary_pass": True},
        )
        self.assertEqual(res["decision"], "REJECT_LOOKAHEAD")

    def test_offline_synthetic_campaign_runs_end_to_end_with_zero_interventions(self):
        summary = run_quant_campaign(
            REPO_ROOT,
            synthetic=True,
            synthetic_seed=42,
            persist_outputs=False,
        )
        self.assertFalse(summary["test_access"])
        self.assertEqual(summary["manual_interventions"], 0)
        self.assertEqual(summary["total_iterations"], 8)
        self.assertEqual(summary["canary_blocked_count"], 1)
        self.assertEqual(len(summary["folds"]), 3)
        self.assertGreater(len(summary["champion"]["equity_curve"]), 50)
        decisions = {row["experiment_id"]: row["decision"] for row in summary["experiments"]}
        self.assertEqual(decisions["qexp_000"], "BASELINE")
        self.assertEqual(decisions["qexp_003"], "REJECT_LOOKAHEAD")

    def test_control_tower_surfaces_quant_campaign_and_api_endpoint(self):
        overview = collect_overview(REPO_ROOT, live_server=False)
        self.assertIn("quant", overview)
        self.assertTrue(overview["quant"]["available"])
        self.assertFalse(overview["quant"]["test_access"])
        self.assertEqual(overview["quant"]["summary"]["canary_blocked_count"], 1)

        server = create_control_tower_server(REPO_ROOT, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/quant")
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertTrue(data["available"])
            self.assertFalse(data["test_access"])
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_gate_requires_complete_matching_fold_evidence(self):
        def fold(i):
            return dict(fold=i, eval_start_date=f"2023-0{i}-01", eval_end_date=f"2023-0{i}-28",
                        net_sharpe=1.0)
        base = dict(net_sharpe=0.0, per_fold=[dict(fold(i), net_sharpe=0.0) for i in (1, 2)])
        candidate = dict(net_sharpe=1.0, rank_ic=0.1, max_drawdown=0.05, daily_turnover=0.1)
        def decide(baseline, rows, **overrides):
            return evaluate_quant_gate(baseline, dict(candidate, per_fold=rows, **overrides),
                                       {"passed": True}, {"min_positive_folds": 2})["decision"]
        self.assertEqual(decide(base, [fold(1), fold(2)]), "KEEP")
        for rows in ([], [fold(1)], [fold(1), fold(1)], [fold(1), fold(3)],
                     [fold(1), dict(fold(2), eval_end_date="2023-02-27")],
                     [fold(1), dict(fold(2), net_sharpe=float("nan"))]):
            with self.subTest(rows=rows):
                self.assertEqual(decide(base, rows), "REJECT")
        self.assertEqual(decide(dict(base, per_fold=base["per_fold"][:1]), [fold(1)]), "REJECT")
        self.assertEqual(decide(base, [fold(1), fold(2)], n_folds=3), "REJECT")

    def test_walk_forward_uses_outgoing_signal_across_boundary_and_carries_weights(self):
        panel = generate_synthetic_market_panel(n_days=180, n_assets=8, seed=7)
        folds = walk_forward_fold_slices(panel.dates, valid_start=panel.dates[100],
                                         valid_end=panel.dates[159], n_folds=2)
        signal = np.tile(np.arange(panel.n_assets), (panel.n_days, 1))
        start = folds[1]["eval_start_idx"]
        for incoming in (signal, -signal):
            expected_signal = signal.copy()
            expected_signal[start:] = incoming[start:]
            expected = evaluate_signal(panel, expected_signal, eval_start_idx=100, eval_end_idx=159,
                                       transaction_cost_bps=25)
            with patch("src.quant.evaluator.build_strategy_signal",
                       side_effect=[(signal, {}), (incoming, {})]) as fit:
                result = evaluate_walk_forward(panel, {}, folds, transaction_cost_bps=25)
            self.assertEqual([call.kwargs["train_end_idx"] for call in fit.call_args_list],
                             [fold["train_end_idx"] for fold in folds])
            self.assertEqual(result["equity_curve"], expected["equity_curve"])
            self.assertEqual([f["n_days"] for f in result["per_fold"]], [29, 30])
            for metric in ("n_days", "daily_turnover", "net_sharpe", "max_drawdown", "total_return"):
                self.assertEqual(result[metric], expected[metric])


if __name__ == "__main__":
    unittest.main()
