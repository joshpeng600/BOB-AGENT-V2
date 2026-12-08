"""End-to-end tests for V2 final polish: ArtifactStore CLI, TaskAdapter sandbox wiring,
multi-seed run_experiment, Control Tower HTTP hardening, and pyproject.toml."""
from __future__ import annotations

import csv
import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from tools import run_agent_cycle, run_experiment
from tools.common import sha256_file
from tools.control_tower import (
    MAX_REQUEST_BODY_BYTES,
    collect_overview,
    create_control_tower_server,
)
from tools.orchestrator.sandbox import run_local_sandbox_cycle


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


class FinalPolishTests(unittest.TestCase):
    def test_cli_handoff_and_artifact_pull_roundtrip_via_artifact_store_uri(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "producer_outputs"
            src_dir.mkdir()
            artifact = src_dir / "valid_predictions.csv"
            artifact.write_text("row_id,user_id,video_id,score\n0,u1,v1,0.75\n", encoding="utf-8")
            store_dir = root / "store"
            runtime_dir = root / "runtime"
            dest_dir = root / "consumer_pulled"

            with mock.patch.object(run_agent_cycle, "repository_root", return_value=REPO_ROOT):
                code_pub = run_agent_cycle.main(
                    [
                        "--action",
                        "handoff",
                        "--experiment",
                        "exp_003",
                        "--recipient",
                        "E",
                        "--artifact-path",
                        str(src_dir),
                        "--runtime-root",
                        str(runtime_dir),
                        "--artifact-store-uri",
                        f"file://{store_dir}",
                    ]
                )
                self.assertEqual(code_pub, 0)
                ref_path = runtime_dir / "artifact_package_ref.json"
                self.assertTrue(ref_path.is_file())
                ref_doc = json.loads(ref_path.read_text(encoding="utf-8"))
                self.assertEqual(ref_doc["backend"], "local_dir")
                self.assertFalse(ref_doc["test_access"])

                code_pull = run_agent_cycle.main(
                    [
                        "--action",
                        "artifact-pull",
                        "--experiment",
                        "exp_003",
                        "--artifact-store-uri",
                        f"file://{store_dir}",
                        "--package-ref",
                        str(ref_path),
                        "--artifact-dest",
                        str(dest_dir),
                    ]
                )
                self.assertEqual(code_pull, 0)
            pulled_files = list(dest_dir.rglob("valid_predictions.csv"))
            self.assertEqual(len(pulled_files), 1)
            self.assertEqual(sha256_file(pulled_files[0]), sha256_file(artifact))

    def test_sandbox_routes_through_task_contract_adapter_and_records_task_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "synthetic_data"
            _write_synthetic_dataset(data_dir)
            result = run_local_sandbox_cycle(
                REPO_ROOT,
                experiment_spec_path=REPO_ROOT / "experiments" / "exp_003.json",
                baseline_config_path=REPO_ROOT / "configs" / "approved" / "exp_001.json",
                candidate_config_path=REPO_ROOT / "configs" / "candidates" / "infonce_fm.json",
                data_dir=data_dir,
                runtime_root=root / "runtime",
                seeds=[0],
                max_batches=1,
                allow_real_valid=False,
            )
            self.assertEqual(result["task_id"], "kuairand_within_user_ranking")
            self.assertFalse(result["test_access"])

    def test_run_experiment_native_multiseed_cli_and_unauthorized_seed_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "synthetic_data"
            out_dir = root / "exp_003_multi"
            _write_synthetic_dataset(data_dir)
            real_head = run_experiment._git_state(REPO_ROOT)[0]

            with mock.patch.object(
                run_experiment, "_git_state", return_value=(real_head, True)
            ), mock.patch.object(
                run_experiment, "_git_is_ancestor", return_value=True
            ):
                code = run_experiment.main(
                    [
                        "--experiment-spec",
                        str(REPO_ROOT / "experiments" / "exp_003.json"),
                        "--config",
                        str(REPO_ROOT / "configs" / "candidates" / "infonce_fm.json"),
                        "--data-dir",
                        str(data_dir),
                        "--output-dir",
                        str(out_dir),
                        "--seeds",
                        "0,1",
                        "--max-batches",
                        "1",
                        "--synthetic-smoke",
                        "--mode",
                        "valid-only",
                    ]
                )
                self.assertEqual(code, 0)
                summary_path = out_dir / "multi_seed_summary.json"
                self.assertTrue(summary_path.is_file())
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                self.assertEqual(summary["experiment_id"], "exp_003")
                self.assertEqual(summary["seeds"], [0, 1])
                self.assertEqual(summary["seed_count"], 2)
                self.assertFalse(summary["test_access"])
                self.assertTrue((out_dir / "seed_0" / "run_manifest.json").is_file())
                self.assertTrue((out_dir / "seed_1" / "run_manifest.json").is_file())

                # Unauthorized seed 7 must still fail closed
                bad_code = run_experiment.main(
                    [
                        "--experiment-spec",
                        str(REPO_ROOT / "experiments" / "exp_003.json"),
                        "--config",
                        str(REPO_ROOT / "configs" / "candidates" / "infonce_fm.json"),
                        "--data-dir",
                        str(data_dir),
                        "--output-dir",
                        str(root / "bad_seed"),
                        "--seeds",
                        "7",
                        "--max-batches",
                        "1",
                        "--synthetic-smoke",
                        "--mode",
                        "valid-only",
                    ]
                )
                self.assertEqual(bad_code, 1)

    def test_control_tower_http_security_csrf_413_and_readiness_endpoint(self):
        overview = collect_overview(REPO_ROOT, live_server=False)
        self.assertIn("readiness", overview)
        self.assertTrue(overview["readiness"]["protected_files"]["all_ok"])

        server = create_control_tower_server(REPO_ROOT, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. GET /api/readiness succeeds
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/readiness")
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertTrue(body["protected_files"]["all_ok"])
            self.assertFalse(body["test_access"])
            conn.close()

            # 2. Cross-origin POST is rejected with 403
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST",
                "/api/authorization-preview",
                body=json.dumps({"experiment_ids": "exp_003"}),
                headers={
                    "Content-Type": "application/json",
                    "Origin": "https://evil.example",
                },
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 403)
            conn.close()

            # 3. Oversized POST body is rejected with 413
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            oversized = "{" + (" " * (MAX_REQUEST_BODY_BYTES + 16)) + "}"
            conn.request(
                "POST",
                "/api/authorization-preview",
                body=oversized,
                headers={
                    "Content-Type": "application/json",
                    "Origin": f"http://127.0.0.1:{port}",
                },
            )
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 413)
            conn.close()

            # 4. Same-origin valid POST succeeds with 200
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST",
                "/api/authorization-preview",
                body=json.dumps(
                    {
                        "experiment_ids": "exp_003",
                        "max_completed_experiments": 1,
                        "max_role_steps": 8,
                        "allowed_governance_tiers": ["config_only"],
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
            self.assertTrue(data["valid"])
            self.assertFalse(data["test_access"])
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_pyproject_toml_declares_layered_extras(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        for needle in (
            'name = "bob-agent-v2"',
            "[project.optional-dependencies]",
            "lightgbm",
            "torch",
            "boto3",
            "pytest",
        ):
            self.assertIn(needle, pyproject)


if __name__ == "__main__":
    unittest.main()
