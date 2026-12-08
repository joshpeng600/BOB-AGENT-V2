"""Tests for exp_003 InfoNCE config/spec readiness and environment diagnostics."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_repository_contracts import governance_tier_violations
from tools.common import sha256_file
from tools.env_readiness import collect_env_readiness
from tools.orchestrator.sandbox import run_local_sandbox_cycle
from tools.validate_contract import validate_contract


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_dataset(data_dir: Path) -> None:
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
                writer.writerow(
                    [20220408 + (vid % 5), f"u{u}", f"v{vid}", str(vid % 2), 10000 + vid * 1000, int((u + vid) % 2)]
                )

    with (data_dir / "log_standard_4_22_to_5_08_pure.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "user_id", "video_id", "tab", "duration_ms", "long_view"])
        for u in range(1, 5):
            for vid in range(1, 5):
                writer.writerow(
                    [20220422 + (vid % 3), f"u{u}", f"v{vid}", str(vid % 2), 12000 + vid * 1000, int((u + vid) % 2)]
                )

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


class Exp003AndReadinessTests(unittest.TestCase):
    def test_exp003_spec_and_infonce_candidate_pass_contracts(self):
        spec = json.loads((REPO_ROOT / "experiments" / "exp_003.json").read_text(encoding="utf-8"))
        candidate = json.loads(
            (REPO_ROOT / "configs" / "candidates" / "infonce_fm.json").read_text(encoding="utf-8")
        )
        validate_contract("experiment_spec", spec)
        self.assertEqual(governance_tier_violations(spec), [])
        self.assertEqual(spec["experiment_id"], "exp_003")
        self.assertEqual(spec["governance_tier"], "config_only")
        self.assertEqual(spec["objective"], "same_user_infonce")
        self.assertEqual(spec["seeds"], [0, 1, 2])
        self.assertFalse(spec["task"]["test_access_allowed"])
        self.assertEqual(candidate["objective"]["name"], "same_user_infonce")
        self.assertEqual(candidate["status"], "candidate_not_validated")
        self.assertEqual(candidate["evaluation_split"], "valid")

    def test_exp003_multiseed_synthetic_sandbox_smoke_executes_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "synthetic_data"
            out_dir = root / "sandbox_out"
            _write_synthetic_dataset(data_dir)
            result = run_local_sandbox_cycle(
                REPO_ROOT,
                experiment_spec_path=REPO_ROOT / "experiments" / "exp_003.json",
                baseline_config_path=REPO_ROOT / "configs" / "approved" / "exp_001.json",
                candidate_config_path=REPO_ROOT / "configs" / "candidates" / "infonce_fm.json",
                data_dir=data_dir,
                runtime_root=out_dir,
                seeds=[0, 1, 2],
                max_batches=1,
                allow_real_valid=False,
            )
            self.assertEqual(result["experiment_id"], "exp_003")
            self.assertEqual(result["governance_tier"], "config_only")
            self.assertEqual(result["mode"], "local_sandbox_synthetic")
            self.assertFalse(result["formal_metric_evidence"])
            self.assertFalse(result["test_access"])
            self.assertEqual(result["seeds"], [0, 1, 2])
            self.assertEqual(len(result["per_seed"]), 3)
            self.assertIn(result["decision"], {"KEEP", "REJECT"})

    def test_env_readiness_reports_protected_files_spec_and_synthetic_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "dev_data"
            _write_synthetic_dataset(data_dir)
            report = collect_env_readiness(
                REPO_ROOT,
                data_dir=data_dir,
                spec_rel="experiments/exp_003.json",
            )
            self.assertTrue(report["protected_files"]["all_ok"])
            self.assertEqual(report["protected_files"]["verified_count"], 7)
            self.assertTrue(report["experiment_spec"]["ready"])
            self.assertEqual(report["experiment_spec"]["experiment_id"], "exp_003")
            self.assertTrue(report["data"]["ready"])
            self.assertFalse(report["test_access"])
            self.assertIn("local_dir", report["platform"]["artifact_stores"])
            self.assertTrue(report["platform"]["artifact_stores"]["local_dir"]["available"])


if __name__ == "__main__":
    unittest.main()
