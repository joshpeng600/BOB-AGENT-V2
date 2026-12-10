"""Tests for BOB-Quant Pro: LLM Strategist planner, DSR/Beta/Inv-Vol, SHA-256 Quant Lock,
and Interactive Control Tower Live Quant Factor & Canary Lab."""
from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.quant.canary import run_lookahead_canary_audit
from src.quant.data import generate_synthetic_market_panel
from src.quant.evaluator import compute_deflated_sharpe_ratio, evaluate_signal
from src.quant.factors import compute_factor
from src.quant.integrity import verify_quant_protected_files
from src.quant.planner import (
    LLMQuantStrategist,
    ProposalValidationError,
    validate_quant_proposal,
)
from tools.control_tower import create_control_tower_server
from tools.quant_research_loop import run_quant_campaign


REPO_ROOT = Path(__file__).resolve().parents[1]


class QuantProTests(unittest.TestCase):
    def test_deflated_sharpe_ratio_penalizes_multiple_testing(self):
        rng = np.random.default_rng(123)
        pos_rets = rng.normal(0.0012, 0.008, size=252)
        dsr_1 = compute_deflated_sharpe_ratio(pos_rets, n_trials=1)
        dsr_20 = compute_deflated_sharpe_ratio(pos_rets, n_trials=20)
        self.assertGreater(dsr_1, dsr_20)
        self.assertTrue(0.0 <= dsr_20 <= 1.0)
        self.assertTrue(0.0 <= dsr_1 <= 1.0)

        neg_rets = rng.normal(-0.001, 0.01, size=252)
        self.assertLess(compute_deflated_sharpe_ratio(neg_rets, n_trials=5), 0.25)

    def test_inv_vol_weighting_and_crash_protected_momentum_causality(self):
        panel = generate_synthetic_market_panel(n_days=420, n_assets=12, seed=9)
        audit = run_lookahead_canary_audit(
            panel,
            lambda p: compute_factor(p, "crash_protected_mom_12m"),
            probe_indices=[280, 340, 390],
        )
        self.assertTrue(audit["passed"], f"crash_protected_mom_12m failed canary: {audit}")

        sig = compute_factor(panel, "crash_protected_mom_12m")
        res = evaluate_signal(
            panel,
            sig,
            eval_start_idx=260,
            eval_end_idx=410,
            weighting_mode="inv_vol",
            transaction_cost_bps=10.0,
            n_trials=3,
        )
        self.assertEqual(res["weighting_mode"], "inv_vol")
        for key in (
            "deflated_sharpe_ratio",
            "market_beta",
            "annual_volatility",
            "win_rate",
            "profit_factor",
        ):
            self.assertIn(key, res)
            self.assertTrue(np.isfinite(res[key]))

    def test_quant_protected_files_verification_detects_tampering(self):
        ok = verify_quant_protected_files(REPO_ROOT)
        self.assertTrue(ok["all_ok"])
        self.assertEqual(ok["verified_count"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "repo"
            (fake_repo / "governance").mkdir(parents=True)
            (fake_repo / "src" / "quant").mkdir(parents=True)
            shutil.copy2(
                REPO_ROOT / "governance" / "quant_protected_files.json",
                fake_repo / "governance" / "quant_protected_files.json",
            )
            shutil.copy2(
                REPO_ROOT / "src" / "quant" / "evaluator.py",
                fake_repo / "src" / "quant" / "evaluator.py",
            )
            shutil.copy2(
                REPO_ROOT / "src" / "quant" / "canary.py",
                fake_repo / "src" / "quant" / "canary.py",
            )
            self.assertTrue(verify_quant_protected_files(fake_repo)["all_ok"])

            # Tamper with evaluator.py
            (fake_repo / "src" / "quant" / "evaluator.py").write_text("# tampered\n", encoding="utf-8")
            tampered = verify_quant_protected_files(fake_repo)
            self.assertFalse(tampered["all_ok"])
            self.assertEqual(tampered["verified_count"], 1)

    def test_llm_strategist_validates_repairs_and_drives_campaign(self):
        with self.assertRaises(ProposalValidationError):
            validate_quant_proposal(
                {
                    "name": "bad_leaky",
                    "hypothesis": "cheat",
                    "single_change": "use leaky factor",
                    "strategy": {"kind": "single_factor", "factor": "leaky_future_return"},
                },
                experiment_id="qexp_001",
            )

        calls = {"n": 0}

        def _fake_llm_invoker(prompt: str) -> tuple[str, dict[str, int]]:
            calls["n"] += 1
            if calls["n"] == 1:
                # First call intentionally emits an invalid factor to test self-repair retry
                return (
                    json.dumps(
                        {
                            "name": "invalid_first_try",
                            "single_change": "bad factor",
                            "hypothesis": "triggers repair",
                            "strategy": {"kind": "single_factor", "factor": "nonexistent_factor"},
                        }
                    ),
                    {"input_tokens": 200, "output_tokens": 50, "total_tokens": 250},
                )
            return (
                "```json\n"
                + json.dumps(
                    {
                        "name": "llm_proposed_inv_vol_ridge",
                        "single_change": "LLM proposal: inv_vol 2-factor ridge with EMA=8",
                        "hypothesis": "Combine 12m momentum and vol-scaled momentum under inv_vol weighting.",
                        "reasoning": "Observed high baseline turnover; risk-parity + EMA reduces drag.",
                        "strategy": {
                            "kind": "walk_forward_ridge",
                            "factors": ["mom_252d_skip21", "vol_scaled_mom_120d"],
                            "ridge_alpha": 40.0,
                            "horizon": 10,
                            "ema_span": 8,
                            "rebalance_buffer": 0.30,
                            "weighting_mode": "inv_vol",
                        },
                    }
                )
                + "\n```",
                {"input_tokens": 300, "output_tokens": 120, "total_tokens": 420},
            )

        strategist = LLMQuantStrategist(
            backend_name="http_api",
            repo_root=REPO_ROOT,
            max_retries=2,
            invoker=_fake_llm_invoker,
        )
        summary = run_quant_campaign(
            REPO_ROOT,
            synthetic=True,
            synthetic_seed=7,
            persist_outputs=False,
            planner_mode="llm",
            max_iterations=2,
            strategist=strategist,
        )
        self.assertEqual(summary["planner_mode"], "llm")
        self.assertEqual(summary["total_iterations"], 2)
        self.assertEqual(summary["total_llm_tokens"], 670)
        self.assertEqual(summary["experiments"][1]["name"], "llm_proposed_inv_vol_ridge")
        self.assertEqual(summary["experiments"][1]["weighting_mode"], "inv_vol")
        self.assertTrue(summary["experiments"][1]["canary_passed"])
        self.assertFalse(summary["test_access"])

    def test_control_tower_interactive_quant_backtest_endpoint_and_csrf(self):
        server = create_control_tower_server(REPO_ROOT, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. Valid causal single_factor backtest returns 200 + Canary PASS + equity curve
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
            conn.request(
                "POST",
                "/api/quant-backtest",
                body=json.dumps(
                    {
                        "kind": "single_factor",
                        "factor": "mom_252d_skip21",
                        "weighting_mode": "inv_vol",
                        "ema_span": 8,
                        "rebalance_buffer": 0.30,
                        "transaction_cost_bps": 10.0,
                        "data_mode": "synthetic",
                    }
                ),
                headers={
                    "Content-Type": "application/json",
                    "Origin": f"http://127.0.0.1:{port}",
                },
            )
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertEqual(data["status"], "CAUSALITY_VERIFIED_BACKTEST_COMPLETE")
            self.assertTrue(data["canary_audit"]["passed"])
            self.assertFalse(data["test_access"])
            self.assertIn("deflated_sharpe_ratio", data["metrics"])
            self.assertIn("market_beta", data["metrics"])
            self.assertGreater(len(data["equity_curve"]), 50)
            conn.close()

            # 2. Leaky control is caught live by Canary
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
            conn.request(
                "POST",
                "/api/quant-backtest",
                body=json.dumps(
                    {
                        "kind": "single_factor",
                        "factor": "leaky_future_return",
                        "data_mode": "synthetic",
                    }
                ),
                headers={
                    "Content-Type": "application/json",
                    "Origin": f"http://127.0.0.1:{port}",
                },
            )
            resp = conn.getresponse()
            leaky = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertEqual(leaky["status"], "REJECT_LOOKAHEAD")
            self.assertFalse(leaky["canary_audit"]["passed"])
            conn.close()

            # 3. Cross-origin POST rejected with 403
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST",
                "/api/quant-backtest",
                body=json.dumps({"kind": "single_factor", "factor": "mom_20d", "data_mode": "synthetic"}),
                headers={
                    "Content-Type": "application/json",
                    "Origin": "https://attacker.example",
                },
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 403)
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_llm_strategist_real_http_api_transport_and_missing_key_handling(self):
        class _MockOpenAIHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                reply = {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "name": "http_api_live_proposal",
                                        "single_change": "test live OpenAI-compatible HTTP transport",
                                        "hypothesis": "Verify real HTTP transport parses proposal and tokens.",
                                        "reasoning": "End-to-end HTTP transport verification.",
                                        "strategy": {
                                            "kind": "single_factor",
                                            "factor": "mom_252d_skip21",
                                            "ema_span": 10,
                                            "rebalance_buffer": 0.30,
                                            "weighting_mode": "inv_vol",
                                        },
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 111, "completion_tokens": 44, "total_tokens": 155},
                }
                body = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with mock.patch.dict(
                os.environ,
                {
                    "BOB_AGENT_API_BASE_URL": f"http://127.0.0.1:{port}/v1",
                    "BOB_AGENT_API_KEY": "test-key",
                },
                clear=False,
            ):
                strategist = LLMQuantStrategist(backend_name="http_api", repo_root=REPO_ROOT)
                proposal, telemetry = strategist.propose(
                    eda={"n_assets": 25}, history=[], experiment_id="qexp_001"
                )
                self.assertEqual(proposal["name"], "http_api_live_proposal")
                self.assertEqual(telemetry["total_tokens"], 155)
                self.assertEqual(telemetry["input_tokens"], 111)
                self.assertEqual(telemetry["output_tokens"], 44)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

        # Missing credentials should return a clean CycleError, never AttributeError
        with mock.patch.dict(os.environ, {}, clear=True):
            from tools.orchestrator.constants import CycleError

            strategist = LLMQuantStrategist(backend_name="http_api", repo_root=REPO_ROOT)
            with self.assertRaises(CycleError):
                strategist.propose(eda={"n_assets": 25}, history=[], experiment_id="qexp_001")

    def test_llm_strategist_normalizes_single_factor_list_and_blocks_duplicate_strategy(self):
        # Single-element factors list normalizes cleanly for single_factor
        normalized = validate_quant_proposal(
            {
                "name": "single_list_norm",
                "single_change": "use mom_252d_skip21",
                "hypothesis": "test normalization",
                "strategy": {"kind": "single_factor", "factors": ["mom_252d_skip21"], "ema_span": 5},
            },
            experiment_id="qexp_001",
        )
        self.assertEqual(normalized["strategy"]["factor"], "mom_252d_skip21")

        # Duplicate strategy proposal triggers automatic retry
        prior = [
            {
                "experiment_id": "qexp_000",
                "name": "baseline_mom_20d",
                "decision": "BASELINE",
                "canary_audit": {"passed": True},
                "metrics": {"net_sharpe": -2.0, "rank_ic": -0.01, "max_drawdown": 0.19, "daily_turnover": 0.38},
                "strategy": {
                    "kind": "single_factor",
                    "factor": "mom_20d",
                    "ema_span": 1,
                    "rebalance_buffer": 0.0,
                    "weighting_mode": "equal",
                },
            }
        ]
        calls = {"n": 0}

        def _dup_then_fresh(prompt: str) -> tuple[str, dict[str, int]]:
            calls["n"] += 1
            if calls["n"] == 1:
                return (
                    json.dumps(
                        {
                            "name": "dup_baseline",
                            "single_change": "same as baseline",
                            "hypothesis": "duplicate test",
                            "strategy": prior[0]["strategy"],
                        }
                    ),
                    {"input_tokens": 50, "output_tokens": 20, "total_tokens": 70},
                )
            return (
                json.dumps(
                    {
                        "name": "fresh_inv_vol",
                        "single_change": "switch to crash_protected_mom_12m",
                        "hypothesis": "novel causal hypothesis",
                        "strategy": {
                            "kind": "single_factor",
                            "factor": "crash_protected_mom_12m",
                            "ema_span": 10,
                            "rebalance_buffer": 0.30,
                            "weighting_mode": "inv_vol",
                        },
                    }
                ),
                {"input_tokens": 60, "output_tokens": 30, "total_tokens": 90},
            )

        strat = LLMQuantStrategist(backend_name="http_api", invoker=_dup_then_fresh, max_retries=2)
        prop, tel = strat.propose(eda={"n_assets": 25}, history=prior, experiment_id="qexp_001")
        self.assertEqual(prop["name"], "fresh_inv_vol")
        self.assertEqual(tel["attempts"], 2)
        self.assertEqual(tel["total_tokens"], 160)
        self.assertIn("duplicate strategy", tel["recovery_events"][0])


if __name__ == "__main__":
    unittest.main()
