"""Tests for pluggable AgentBackend, cross-host ArtifactStore, and TaskContract/TaskAdapter."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.orchestrator.artifact_store import (
    GitHubReleaseArtifactStore,
    LocalDirectoryArtifactStore,
    S3ArtifactStore,
    _extract_and_verify_tarball,
    _pack_verified_tarball,
    artifact_stores_status,
    create_artifact_store,
)
from tools.orchestrator.backends import (
    agent_backends_status,
    get_agent_backend,
    list_agent_backends,
    parse_role_backends,
    resolve_role_backend,
)
from tools.orchestrator.constants import CycleError
from tools.orchestrator.task_plugin import (
    get_task_adapter,
    list_task_adapters,
    load_task_contract,
    validate_task_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class AgentBackendTests(unittest.TestCase):
    def test_builtin_backends_registered_and_role_routing_works(self):
        names = list_agent_backends()
        for expected in ("codex", "claude", "gemini", "http_api"):
            self.assertIn(expected, names)
        status = agent_backends_status()
        self.assertEqual(set(status.keys()), set(names))

        mapping = parse_role_backends("A=claude, B=codex, E=gemini")
        self.assertEqual(mapping, {"A": "claude", "B": "codex", "E": "gemini"})
        self.assertEqual(resolve_role_backend("A", role_backends=mapping).name, "claude")
        self.assertEqual(resolve_role_backend("E", role_backends=mapping).name, "gemini")
        self.assertEqual(resolve_role_backend("D", role_backends=mapping).name, "codex")

        with self.assertRaises(CycleError):
            parse_role_backends("Z=codex")
        with self.assertRaises(CycleError):
            parse_role_backends("A=unknown_agent")

    def test_claude_gemini_and_http_api_command_construction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            schema = root / "schema.json"
            schema.write_text('{"type":"object"}', encoding="utf-8")
            out = root / "last.json"

            claude = get_agent_backend("claude")
            cmd = claude.build_command(
                executable="/usr/local/bin/claude",
                worktree=root,
                schema=schema,
                last_message=out,
                session_id="sess-42",
                git_metadata_dir=root / ".git",
            )
            self.assertIn("--resume", cmd)
            self.assertIn("sess-42", cmd)
            self.assertIn("--json-schema", cmd)
            self.assertEqual(
                claude.extract_session_id(json.dumps({"session_id": "sess-42"}) + "\n"),
                "sess-42",
            )

            gemini = get_agent_backend("gemini")
            gcmd = gemini.build_command(
                executable="/usr/local/bin/gemini",
                worktree=root,
                schema=schema,
                last_message=out,
                session_id="gem-7",
            )
            self.assertIn("--output-format", gcmd)
            self.assertIn("gem-7", gcmd)

            http_backend = get_agent_backend("http_api")
            with patch.dict(os.environ, {"BOB_AGENT_API_BASE_URL": ""}, clear=False):
                with self.assertRaisesRegex(CycleError, "BOB_AGENT_API_BASE_URL"):
                    http_backend.find_executable()
            with patch.dict(
                os.environ,
                {"BOB_AGENT_API_BASE_URL": "https://api.example.com/v1", "BOB_AGENT_API_MODEL": "test-model"},
                clear=False,
            ):
                ep = http_backend.find_executable()
                hcmd = http_backend.build_command(
                    executable=ep, worktree=root, schema=schema, last_message=out
                )
                self.assertIn("https://api.example.com/v1", hcmd)
                self.assertIn("test-model", hcmd)


class ArtifactStoreTests(unittest.TestCase):
    def test_uri_factory_selects_store_backends(self):
        self.assertIsInstance(create_artifact_store("/tmp/store"), LocalDirectoryArtifactStore)
        self.assertIsInstance(create_artifact_store("file:///tmp/store"), LocalDirectoryArtifactStore)
        s3 = create_artifact_store("s3://my-bucket/bob/prefix")
        self.assertIsInstance(s3, S3ArtifactStore)
        self.assertEqual(s3.bucket, "my-bucket")
        self.assertEqual(s3.prefix, "bob/prefix")
        ghr = create_artifact_store("gh-release://joshpeng600/BOB-AGENT-V2")
        self.assertIsInstance(ghr, GitHubReleaseArtifactStore)
        self.assertEqual(ghr.repo_slug, "joshpeng600/BOB-AGENT-V2")
        self.assertTrue(artifact_stores_status()["local_dir"]["available"])

    def test_local_store_publish_verify_and_fetch_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "outputs"
            src.mkdir()
            (src / "valid_predictions.csv").write_bytes(b"row_id,score\n0,0.75\n")
            store = create_artifact_store(root / "private_store")
            ref = store.publish(experiment_id="exp_010", artifact_paths=[src])
            self.assertFalse(ref["git_upload_allowed"])
            self.assertFalse(ref["test_access"])
            self.assertTrue(store.verify(ref))
            fetched = store.fetch(ref, root / "fetched_for_e")
            self.assertEqual(
                (fetched / "root_000" / "valid_predictions.csv").read_bytes(),
                b"row_id,score\n0,0.75\n",
            )

    def test_cross_host_tarball_pack_verify_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "pkg"
            src.mkdir()
            (src / "valid_predictions.csv").write_bytes(b"row_id,score\n0,0.9\n")
            stage = root / "stage"
            stage.mkdir()
            tar_path, bundle_sha, records = _pack_verified_tarball("exp_011", [src], stage)
            extracted = _extract_and_verify_tarball(
                tar_path, bundle_sha, records, root / "dest_ok"
            )
            self.assertEqual(
                (extracted / "root_000" / "valid_predictions.csv").read_bytes(),
                b"row_id,score\n0,0.9\n",
            )
            # Tampering with bundle bytes fails closed
            tar_path.write_bytes(tar_path.read_bytes() + b"corrupt")
            with self.assertRaisesRegex(CycleError, "SHA-256 mismatch"):
                _extract_and_verify_tarball(tar_path, bundle_sha, records, root / "dest_bad")


class TaskPluginTests(unittest.TestCase):
    def test_loads_canonical_kuairand_task_contract_and_enforces_test_isolation(self):
        contract = load_task_contract(REPO_ROOT)
        self.assertEqual(contract.task_id, "kuairand_within_user_ranking")
        self.assertEqual(contract.evaluation_split, "valid")
        self.assertFalse(contract.test_access_allowed)
        self.assertEqual(contract.maximum_development_date, 20220428)
        self.assertIn("kuairand_within_user_ranking", list_task_adapters())
        self.assertIn("tabular_binary_auc", list_task_adapters())

        bad_split = dict(contract.raw, evaluation_split="test")
        with self.assertRaisesRegex(CycleError, "never be 'test'"):
            validate_task_contract(bad_split)
        bad_test = dict(contract.raw, test_access_allowed=True)
        with self.assertRaisesRegex(CycleError, "explicitly false"):
            validate_task_contract(bad_test)

    def test_generic_tabular_binary_auc_adapter_works_and_blocks_test_file(self):
        adapter = get_task_adapter("tabular_binary_auc")
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "train.json").write_text(
                json.dumps({"rows": [{"id": 1, "label": 1}, {"id": 2, "label": 0}]}),
                encoding="utf-8",
            )
            (data / "valid.json").write_text(
                json.dumps(
                    {
                        "rows": [
                            {"id": 10, "label": 1},
                            {"id": 11, "label": 0},
                            {"id": 12, "label": 1},
                            {"id": 13, "label": 0},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            splits = adapter.load_development_splits(data)
            self.assertEqual(len(splits["valid"]), 4)
            perfect = adapter.evaluate_validation(splits["valid"], [0.9, 0.1, 0.8, 0.2])
            self.assertAlmostEqual(perfect["AUC"], 1.0, places=6)
            self.assertAlmostEqual(perfect["primary"], 1.0, places=6)

            (data / "test.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(CycleError, "test.json"):
                adapter.load_development_splits(data)


if __name__ == "__main__":
    unittest.main()
