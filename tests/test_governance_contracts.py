import json
from pathlib import Path
import subprocess
import unittest

from scripts.check_repository_contracts import (
    contract_field_violations,
    contract_sha_format_violations,
    experiment_violations,
    governance_tier_violations,
    provenance_violations,
)


ROOT = Path(__file__).resolve().parents[1]


class GovernanceContractTests(unittest.TestCase):
    def test_policy_thresholds_are_fixed(self):
        policy = json.loads((ROOT / "governance" / "policy.json").read_text(encoding="utf-8"))
        self.assertEqual(policy["epsilon"], 0.002)
        self.assertEqual(policy["consecutive_no_improve"], 3)
        self.assertEqual(policy["automatic_repair"]["max_attempts"], 1)
        self.assertFalse(policy["test_evaluation"]["ordinary_experiments_allowed"])

    def test_ordinary_experiment_rejects_test_scoring(self):
        document = {"evaluation_split": "test", "test_metrics": ["GAUC"]}
        self.assertEqual(len(experiment_violations(document)), 2)

    def test_validation_experiment_is_allowed(self):
        document = {"evaluation_split": "validation", "metrics": ["GAUC", "nDCG@5"]}
        self.assertEqual(experiment_violations(document), [])

    def test_artifact_requires_full_commit_sha(self):
        bad = {"contract_type": "run_manifest", "commit_sha": "abc123", "artifacts": []}
        placeholder = {"contract_type": "metrics", "commit_sha": "0" * 40}
        good = {"contract_type": "run_manifest", "commit_sha": "a" * 40, "artifacts": []}
        self.assertTrue(provenance_violations(bad, Path("run_manifest.json")))
        self.assertTrue(provenance_violations(placeholder, Path("metrics.json")))
        self.assertEqual(provenance_violations(good, Path("run_manifest.json")), [])

    def test_canonical_contract_fields_are_enforced(self):
        old = {"contract_type": "metrics", "exp_id": "x", "base_commit": "a" * 40}
        current = {
            "contract_type": "metrics",
            "experiment_id": "x",
            "commit_sha": "a" * 40,
        }
        self.assertTrue(contract_field_violations(old))
        self.assertEqual(contract_field_violations(current), [])

    def test_approval_contract_uses_approved_against_sha(self):
        old = {
            "contract_type": "experiment_spec",
            "experiment_id": "exp_001",
            "commit_sha": "a" * 40,
        }
        current = {
            "contract_type": "experiment_spec",
            "experiment_id": "exp_001",
            "approved_against_commit_sha": "a" * 40,
        }
        self.assertTrue(contract_field_violations(old))
        self.assertEqual(contract_field_violations(current), [])

    def test_proposal_implementation_sha_is_optional(self):
        proposal = {
            "contract_type": "model_proposal",
            "experiment_id": "exp_001",
            "approved_against_commit_sha": "a" * 40,
            "implementation_commit_sha": None,
        }
        self.assertEqual(contract_field_violations(proposal), [])
        self.assertEqual(contract_sha_format_violations(proposal), [])

    def test_concrete_approval_sha_must_be_full_and_non_placeholder(self):
        short = {
            "contract_type": "handoff",
            "experiment_id": "exp_001",
            "approved_against_commit_sha": "abc123",
        }
        placeholder = {**short, "approved_against_commit_sha": "0" * 40}
        current = {**short, "approved_against_commit_sha": "a" * 40}
        self.assertTrue(contract_sha_format_violations(short))
        self.assertTrue(contract_sha_format_violations(placeholder))
        self.assertEqual(contract_sha_format_violations(current), [])

    def test_all_protected_text_is_checked_out_with_lf(self):
        paths = [
            entry["path"]
            for entry in json.loads(
                (ROOT / "governance" / "protected_files.json").read_text(encoding="utf-8")
            )["files"]
        ] + ["governance/protected_files.json", "protected_manifest.json"]
        result = subprocess.run(
            ["git", "check-attr", "eol", "--", *paths],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        for path in paths:
            self.assertIn(f"{path}: eol: lf", result.stdout)

    def test_policy_defines_standard_and_config_only_tiers(self):
        policy = json.loads((ROOT / "governance" / "policy.json").read_text(encoding="utf-8"))
        tiers = policy["governance_tiers"]
        self.assertIn("standard", tiers)
        self.assertIn("config_only", tiers)
        self.assertFalse(tiers["standard"]["allow_a_candidate_config"])
        self.assertTrue(tiers["config_only"]["allow_a_candidate_config"])
        self.assertTrue(tiers["config_only"]["requires_independent_b_execution"])
        self.assertTrue(tiers["config_only"]["requires_independent_e_evaluation"])
        self.assertIn("src/models/", tiers["config_only"]["forbidden_changed_prefixes"])
        self.assertIn("starter/", tiers["config_only"]["forbidden_changed_prefixes"])

    def test_governance_tier_violations_enforces_config_only_eligibility(self):
        valid = {
            "contract_type": "experiment_spec",
            "governance_tier": "config_only",
            "change_type": "hyperparameter_only",
            "scope": {
                "new_features_allowed": False,
                "model_family_change_allowed": False,
                "official_evaluator_change_allowed": False,
                "model_or_training_source_change_allowed": False,
            },
        }
        self.assertEqual(governance_tier_violations(valid), [])
        bad_change = {**valid, "change_type": "loss_only"}
        self.assertTrue(governance_tier_violations(bad_change))
        bad_scope = {
            **valid,
            "scope": {**valid["scope"], "model_or_training_source_change_allowed": True},
        }
        self.assertTrue(governance_tier_violations(bad_scope))
        bad_tier = {**valid, "governance_tier": "unbounded"}
        self.assertTrue(governance_tier_violations(bad_tier))

    def test_slimmed_current_state_archives_and_canonical_starter_only(self):
        state = json.loads(
            (ROOT / "coordination" / "current_state.json").read_text(encoding="utf-8")
        )
        self.assertIn("state_archives", state)
        for exp_id, relative in state["state_archives"].items():
            archive_path = ROOT / relative
            self.assertTrue(archive_path.is_file(), f"missing archive for {exp_id}: {relative}")
            payload = json.loads(archive_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["experiment_id"], exp_id)
        self.assertFalse((ROOT / "baseline").exists())
        self.assertTrue((ROOT / "starter" / "evaluate.py").is_file())


if __name__ == "__main__":
    unittest.main()
