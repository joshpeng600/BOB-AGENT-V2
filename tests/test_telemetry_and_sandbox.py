"""Tests for wall-time/token telemetry and local lightweight governed sandbox cycles."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.common import sha256_file
from tools.orchestrator.constants import CycleError
from tools.orchestrator.governance import evaluate_multi_seed_decision, parse_seeds
from tools.orchestrator.sandbox import run_local_sandbox_cycle
from tools.orchestrator.telemetry import (
    aggregate_telemetry,
    extract_token_usage,
    record_step_telemetry,
    summarize_telemetry_log,
)
from tools.summarize_experiments import (
    REQUIRED_COLUMNS,
    render_summary_markdown,
    sync_experiments_csv,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_dev_dataset(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "video_features_basic_pure.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_id", "author_id"])
        for vid in range(1, 9):
            writer.writerow([f"v{vid}", f"a{(vid % 3) + 1}"])

    with (data_dir / "log_standard_4_08_to_4_21_pure.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "user_id", "video_id", "tab", "duration_ms", "long_view"])
        for u in range(1, 7):
            for vid in range(1, 7):
                writer.writerow([20220408 + (vid % 5), f"u{u}", f"v{vid}", str(vid % 2), 10000 + vid * 1000, int((u + vid) % 2)])

    with (data_dir / "log_standard_4_22_to_5_08_pure.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "user_id", "video_id", "tab", "duration_ms", "long_view"])
        for u in range(1, 5):
            for vid in range(1, 5):
                writer.writerow([20220422 + (vid % 3), f"u{u}", f"v{vid}", str(vid % 2), 12000 + vid * 1000, int((u + vid) % 2)])

    files = {}
    for name in (
        "video_features_basic_pure.csv",
        "log_standard_4_08_to_4_21_pure.csv",
        "log_standard_4_22_to_5_08_pure.csv",
    ):
        files[name] = {"sha256": sha256_file(data_dir / name)}
    (data_dir / "dataset_manifest.json").write_text(
        json.dumps({"max_date": 20220428, "test_rows": 0, "files": files}),
        encoding="utf-8",
    )


class TelemetryAndSandboxTests(unittest.TestCase):
    def test_extract_token_usage_parses_codex_jsonl_events(self):
        events = "\n".join(
            [
                json.dumps({"type": "thread.started", "thread_id": "t-1"}),
                "not-json-line",
                json.dumps(
                    {
                        "type": "turn.completed",
                        "usage": {"input_tokens": 1200, "cached_input_tokens": 400, "output_tokens": 300},
                    }
                ),
                json.dumps(
                    {
                        "type": "turn.completed",
                        "turn": {"usage": {"input_tokens": 800, "output_tokens": 200}},
                    }
                ),
            ]
        )
        usage = extract_token_usage(events)
        self.assertEqual(usage["input_tokens"], 2000)
        self.assertEqual(usage["cached_input_tokens"], 400)
        self.assertEqual(usage["output_tokens"], 500)
        self.assertEqual(usage["total_tokens"], 2500)

    def test_record_and_aggregate_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "exp_010"
            record_step_telemetry(
                run_dir,
                experiment_id="exp_010",
                role="A",
                status="COMPLETED",
                wall_time_seconds=1.25,
                token_usage={"input_tokens": 500, "output_tokens": 100, "total_tokens": 600},
                governance_tier="config_only",
            )
            record_step_telemetry(
                run_dir,
                experiment_id="exp_010",
                role="B",
                status="COMPLETED",
                wall_time_seconds=3.5,
                token_usage={"input_tokens": 700, "output_tokens": 200, "total_tokens": 900},
                governance_tier="config_only",
            )
            summary = summarize_telemetry_log(run_dir / "telemetry.jsonl")
            self.assertEqual(summary["total_steps"], 2)
            self.assertAlmostEqual(summary["total_wall_time_seconds"], 4.75, places=3)
            self.assertEqual(summary["total_tokens"], 1500)
            self.assertFalse(summary["test_access"])

            agg = aggregate_telemetry(root)
            self.assertEqual(agg["total_steps"], 2)
            self.assertEqual(agg["total_tokens"], 1500)
            self.assertEqual(agg["by_role"]["B"]["steps"], 1)

    def test_local_sandbox_cycle_runs_end_to_end_with_safety_and_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            data_dir = tmp_root / "dev_data"
            _write_synthetic_dev_dataset(data_dir)
            runtime_root = tmp_root / "runtime"

            spec = json.loads((REPO_ROOT / "experiments" / "exp_002.json").read_text(encoding="utf-8"))
            spec["experiment_id"] = "exp_099"
            spec["governance_tier"] = "config_only"
            spec_path = tmp_root / "exp_099.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")

            baseline_cfg = json.loads((REPO_ROOT / "configs" / "approved" / "exp_001.json").read_text(encoding="utf-8"))
            baseline_cfg["training"]["batch_size"] = 8
            baseline_cfg["training"]["epochs"] = 1
            base_path = tmp_root / "baseline.json"
            base_path.write_text(json.dumps(baseline_cfg), encoding="utf-8")

            cand_cfg = json.loads(json.dumps(baseline_cfg))
            cand_cfg["model"]["optimizer_mode"] = "sparse"
            cand_cfg["objective"]["negatives_per_positive"] = 2
            cand_path = tmp_root / "candidate.json"
            cand_path.write_text(json.dumps(cand_cfg), encoding="utf-8")

            summary = run_local_sandbox_cycle(
                REPO_ROOT,
                experiment_spec_path=spec_path,
                baseline_config_path=base_path,
                candidate_config_path=cand_path,
                data_dir=data_dir,
                runtime_root=runtime_root,
                seed=0,
                max_batches=1,
                allow_real_valid=False,
            )
            self.assertEqual(summary["experiment_id"], "exp_099")
            self.assertEqual(summary["governance_tier"], "config_only")
            self.assertEqual(summary["mode"], "local_sandbox_synthetic")
            self.assertIn(summary["decision"], {"ACCEPT", "REJECT"})
            self.assertFalse(summary["test_access"])
            self.assertFalse(summary["final_approval_created"])
            self.assertFalse(summary["formal_metric_evidence"])
            self.assertGreater(summary["wall_time_seconds"], 0.0)
            self.assertTrue(Path(summary["handoff_manifest"]).is_file())

            # Telemetry log recorded A -> B -> E -> A (4 steps)
            tel = summarize_telemetry_log(runtime_root / "sandbox_exp_099" / "telemetry.jsonl")
            self.assertEqual(tel["total_steps"], 4)
            self.assertEqual(sorted(tel["by_role"].keys()), ["A", "B", "E"])

    def test_parse_seeds_and_multi_seed_decision_rules(self):
        self.assertEqual(parse_seeds("0, 1, 2"), (0, 1, 2))
        self.assertEqual(parse_seeds(None, fallback_seed=7), (7,))
        with self.assertRaises(CycleError):
            parse_seeds("0,1,0")
        with self.assertRaises(CycleError):
            parse_seeds("-1")

        # All seeds improve and mean delta > 0.002 -> ACCEPT
        good = evaluate_multi_seed_decision(
            [
                {"seed": 0, "baseline_primary": 0.600, "candidate_primary": 0.603},
                {"seed": 1, "baseline_primary": 0.601, "candidate_primary": 0.604},
                {"seed": 2, "baseline_primary": 0.599, "candidate_primary": 0.602},
            ],
            epsilon=0.002,
            require_no_seed_regression=True,
        )
        self.assertEqual(good["decision"], "ACCEPT")
        self.assertTrue(good["strict_improvement_pass"])
        self.assertTrue(good["no_seed_regression"])
        self.assertAlmostEqual(good["primary_delta_mean"], 0.003, places=6)

        # Mean delta > 0.002 (+0.003) but seed 2 regressed (-0.002) -> REJECT when guarded
        noisy = evaluate_multi_seed_decision(
            [
                {"seed": 0, "baseline_primary": 0.600, "candidate_primary": 0.610},
                {"seed": 1, "baseline_primary": 0.600, "candidate_primary": 0.601},
                {"seed": 2, "baseline_primary": 0.600, "candidate_primary": 0.598},
            ],
            epsilon=0.002,
            require_no_seed_regression=True,
        )
        self.assertEqual(noisy["decision"], "REJECT")
        self.assertTrue(noisy["mean_improvement_pass"])
        self.assertFalse(noisy["no_seed_regression"])
        self.assertAlmostEqual(noisy["min_seed_delta"], -0.002, places=6)

        # Same noisy result is accepted only when require_no_seed_regression=False
        relaxed = evaluate_multi_seed_decision(
            [
                {"seed": 0, "baseline_primary": 0.600, "candidate_primary": 0.610},
                {"seed": 1, "baseline_primary": 0.600, "candidate_primary": 0.601},
                {"seed": 2, "baseline_primary": 0.600, "candidate_primary": 0.598},
            ],
            epsilon=0.002,
            require_no_seed_regression=False,
        )
        self.assertEqual(relaxed["decision"], "ACCEPT")

    def test_local_sandbox_cycle_supports_multi_seed_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            data_dir = tmp_root / "dev_data"
            _write_synthetic_dev_dataset(data_dir)
            runtime_root = tmp_root / "runtime"

            spec = json.loads((REPO_ROOT / "experiments" / "exp_002.json").read_text(encoding="utf-8"))
            spec["experiment_id"] = "exp_100"
            spec["governance_tier"] = "config_only"
            spec_path = tmp_root / "exp_100.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")

            baseline_cfg = json.loads((REPO_ROOT / "configs" / "approved" / "exp_001.json").read_text(encoding="utf-8"))
            baseline_cfg["training"]["batch_size"] = 8
            baseline_cfg["training"]["epochs"] = 1
            base_path = tmp_root / "baseline.json"
            base_path.write_text(json.dumps(baseline_cfg), encoding="utf-8")

            cand_cfg = json.loads(json.dumps(baseline_cfg))
            cand_cfg["model"]["optimizer_mode"] = "sparse"
            cand_path = tmp_root / "candidate.json"
            cand_path.write_text(json.dumps(cand_cfg), encoding="utf-8")

            summary = run_local_sandbox_cycle(
                REPO_ROOT,
                experiment_spec_path=spec_path,
                baseline_config_path=base_path,
                candidate_config_path=cand_path,
                data_dir=data_dir,
                runtime_root=runtime_root,
                seeds=[0, 1, 2],
                max_batches=1,
                allow_real_valid=False,
            )
            self.assertEqual(summary["seeds"], [0, 1, 2])
            self.assertEqual(summary["seed_count"], 3)
            self.assertEqual(len(summary["per_seed"]), 3)
            self.assertIn("primary_delta_std", summary)
            self.assertIn("min_seed_delta", summary)
            self.assertFalse(summary["test_access"])

            # All 6 frozen prediction files (3 seeds x 2 variants) covered by handoff manifest
            manifest = json.loads(Path(summary["handoff_manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["files"]), 6)

    def test_summarize_experiments_sync_merges_history_and_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "coordination").mkdir(parents=True)
            (repo / "reports").mkdir(parents=True)
            (repo / "coordination" / "experiment_history.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "record_type": "experiment_decision",
                                "experiment_id": "exp_001",
                                "decision": "KEEP",
                                "baseline_primary": 0.6014,
                                "candidate_primary": 0.6039,
                                "primary_delta": 0.0025,
                                "test_access": False,
                            }
                        ),
                        json.dumps(
                            {
                                "record_type": "experiment_decision",
                                "experiment_id": "exp_003",
                                "decision": "ACCEPT",
                                "hypothesis": "Sparse Adam improves ranking",
                                "single_scientific_change": "model.optimizer_mode: dense -> sparse",
                                "baseline_primary": 0.6039,
                                "candidate_primary": 0.6071,
                                "primary_delta": 0.0032,
                                "test_access": False,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            csv_path = repo / "reports" / "experiments.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMNS)
                writer.writeheader()
                writer.writerow(
                    {
                        "experiment_id": "exp_001",
                        "hypothesis": "BPR improves ranking",
                        "code_change": "bce -> bpr",
                        "gauc": "0.6705",
                        "ndcg5": "0.5372",
                        "primary_score": "0.6039",
                        "error": "",
                        "recovery": "KEEP",
                        "manual_intervention": "0",
                        "tokens": "0",
                        "wall_time": "0.0",
                        "gpu_usage": "0.0",
                    }
                )
            record_step_telemetry(
                repo / "artifacts" / "agent_cycle" / "exp_003",
                experiment_id="exp_003",
                role="B",
                status="COMPLETED",
                wall_time_seconds=12.5,
                token_usage={"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
            )

            rows = sync_experiments_csv(repo, csv_path)
            self.assertEqual([r["experiment_id"] for r in rows], ["exp_001", "exp_003"])
            exp3 = rows[1]
            self.assertEqual(exp3["primary_score"], "0.6071")
            self.assertEqual(exp3["tokens"], "1500")
            self.assertEqual(exp3["wall_time"], "12.5")

            md = render_summary_markdown(rows)
            self.assertIn("| Wall (s) | Tokens |", md)
            self.assertIn("exp_003", md)
            self.assertIn("1500", md)

    def test_sandbox_end_to_end_with_infonce_cosine_nfm_and_causal_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            data_dir = tmp_root / "dev_data"
            _write_synthetic_dev_dataset(data_dir)
            runtime_root = tmp_root / "runtime"

            spec = json.loads((REPO_ROOT / "experiments" / "exp_002.json").read_text(encoding="utf-8"))
            spec["experiment_id"] = "exp_101"
            spec["governance_tier"] = "standard"
            spec["change_type"] = "model_only"
            spec["objective"] = "same_user_infonce"
            spec["scope"]["new_features_allowed"] = True
            spec["scope"]["model_family_change_allowed"] = True
            spec["scope"]["model_or_training_source_change_allowed"] = True
            spec_path = tmp_root / "exp_101.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")

            baseline_cfg = json.loads((REPO_ROOT / "configs" / "approved" / "exp_001.json").read_text(encoding="utf-8"))
            baseline_cfg["training"]["batch_size"] = 8
            baseline_cfg["training"]["epochs"] = 2
            base_path = tmp_root / "baseline.json"
            base_path.write_text(json.dumps(baseline_cfg), encoding="utf-8")

            cand_cfg = {
                "model": {
                    "name": "neural_fm",
                    "embedding_dim": 8,
                    "hidden_dim": 8,
                    "learning_rate": 0.01,
                    "l2": 1e-6,
                },
                "objective": {
                    "name": "same_user_infonce",
                    "negatives_per_positive": 2,
                    "temperature": 0.7,
                },
                "training": {
                    "seed": 0,
                    "batch_size": 8,
                    "epochs": 2,
                    "patience": 2,
                    "max_batches": None,
                    "lr_schedule": "cosine",
                    "min_lr_ratio": 0.1,
                },
                "features": {
                    "enabled": [
                        "user_id",
                        "video_id",
                        "author_id",
                        "tab",
                        "dur_bucket",
                        "user_past_long_view_rate_bucket",
                        "video_recent_3d_popularity_bucket",
                        "author_recent_3d_long_view_rate_bucket",
                    ]
                },
            }
            cand_path = tmp_root / "candidate.json"
            cand_path.write_text(json.dumps(cand_cfg), encoding="utf-8")

            summary = run_local_sandbox_cycle(
                REPO_ROOT,
                experiment_spec_path=spec_path,
                baseline_config_path=base_path,
                candidate_config_path=cand_path,
                data_dir=data_dir,
                runtime_root=runtime_root,
                seeds=[0, 1],
                max_batches=1,
                allow_real_valid=False,
            )
            self.assertEqual(summary["experiment_id"], "exp_101")
            self.assertEqual(summary["seeds"], [0, 1])
            self.assertFalse(summary["test_access"])
            self.assertIn(summary["decision"], {"ACCEPT", "REJECT"})


if __name__ == "__main__":
    unittest.main()
