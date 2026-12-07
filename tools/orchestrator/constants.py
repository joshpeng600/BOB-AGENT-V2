"""Shared constants, schemas, and domain dataclasses for the BOB-Agent orchestrator."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

ROLES = ("A", "B", "C", "D", "E")
GOVERNANCE_TIERS = ("standard", "config_only")
CONFIG_ONLY_ALLOWED_CHANGE_TYPES = {"hyperparameter_only", "config_only"}
CONFIG_ONLY_FORBIDDEN_PREFIXES = (
    "starter/",
    "src/data/",
    "src/models/",
    "src/training/",
)
REQUIRED_CHECKS = {
    "protected-files / verify-protected-files",
    "unit-tests / tests",
    "prediction-contract / prediction-contract",
    "repository-contracts / contracts",
}
PROTECTED_AUTOMERGE_PATHS = {
    ".gitattributes",
    "protected_manifest.json",
    "governance/protected_files.json",
}
RELEASE_ONLY_AUTOMERGE_PATHS = {
    "contracts/final_approval.template.json",
    "tools/final_approval.py",
    "tools/final_submission.py",
}
E_OWNED_TOOL_PATHS = {
    "tools/audit_run.py",
    "tools/final_submission.py",
    "tools/safe_evaluate.py",
}
TERMINAL_WORDS = ("COMPLETED", "REJECTED", "ACCEPTED", "CLOSED")
EXPERIMENT_RE = re.compile(r"^exp_(\d{3,})$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class CycleError(RuntimeError):
    """Fail-closed cycle validation error."""


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class CampaignAuthorization:
    """Validated, A-recorded limits for one continuous valid-only campaign."""

    experiment_ids: tuple[str, ...]
    max_completed_experiments: int
    max_role_steps: int
    automatic_public_valid: bool
    authorization_hash: str
    allowed_governance_tiers: tuple[str, ...] = GOVERNANCE_TIERS


@dataclass(frozen=True)
class PrivateRuntimeConfig:
    """Validated paths that must remain outside every Git checkout."""

    config_path: Path
    dev_data_dir: Path
    artifact_root: Path
    fingerprint: str
