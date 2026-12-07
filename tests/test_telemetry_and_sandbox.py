"""Tests for wall-time/token telemetry and local lightweight governed sandbox cycles."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.common import sha256_file
from tools.orchestrator.sandbox import run_local_sandbox_cycle
from tools.orchestrator.telemetry import (
    aggregate_telemetry,
    extract_token_usage,
    record_step_telemetry,
    summarize_telemetry_log,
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


if __name__ == "__main__":
    unittest.main()
