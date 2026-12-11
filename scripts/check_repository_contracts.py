#!/usr/bin/env python3
"""Validate static JSON/TOML, experiment safety, and artifact provenance."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback for unit imports
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
TEST_SCORE_KEYS = re.compile(
    r"(^|_)(test)(_|$).*(score|metric|eval)|(^|_)(score|metric|eval).*(test)(_|$)",
    re.IGNORECASE,
)
FORBIDDEN_CONTRACT_FIELDS = {"exp_id", "base_commit", "commit", "frozen_commit"}
CONTRACT_SHA_FIELDS = {
    "experiment_spec": "approved_against_commit_sha",
    "approved_config": "approved_against_commit_sha",
    "handoff": "approved_against_commit_sha",
    "decision_request": "approved_against_commit_sha",
    "feature_proposal": "approved_against_commit_sha",
    "model_proposal": "approved_against_commit_sha",
    "run_manifest": "commit_sha",
    "metrics": "commit_sha",
    "final_approval": "commit_sha",
}
OPTIONAL_IMPLEMENTATION_SHA_CONTRACTS = {"feature_proposal", "model_proposal"}
GOVERNANCE_TIERS = {"standard", "config_only"}
CONFIG_ONLY_CHANGE_TYPES = {"hyperparameter_only", "config_only"}


def json_files(paths: Iterable[Path]) -> Iterable[Path]:
    for base in paths:
        if base.exists():
            yield from sorted(base.rglob("*.json"))


def walk(value: Any, path: str = "$") -> Iterable[tuple[str, str, Any]]:
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            yield child_path, str(key), child
            yield from walk(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk(child, f"{path}[{index}]")


def experiment_violations(document: Any) -> list[str]:
    violations: list[str] = []
    for path, key, value in walk(document):
        if TEST_SCORE_KEYS.search(key):
            violations.append(f"{path}: test scoring/evaluation key is forbidden")
        if key.lower() in {"evaluation_split", "scoring_split", "metric_split"}:
            if isinstance(value, str) and value.lower() == "test":
                violations.append(f"{path}: ordinary experiments must use validation")
    return violations


def provenance_violations(document: Any, source: Path) -> list[str]:
    if not isinstance(document, dict):
        return []
    is_artifact_record = document.get("contract_type") in {"run_manifest", "metrics"}
    has_artifacts = bool(document.get("artifacts"))
    if not (is_artifact_record or has_artifacts):
        return []
    sha = document.get("commit_sha")
    if not isinstance(sha, str) or not FULL_SHA.fullmatch(sha) or sha == "0" * 40:
        return [f"{source}: artifact/metric record requires a full lowercase 40-character commit_sha"]
    return []


def contract_field_violations(document: Any) -> list[str]:
    violations: list[str] = []
    for path, key, _value in walk(document):
        if key in FORBIDDEN_CONTRACT_FIELDS:
            violations.append(f"{path}: deprecated contract field; use experiment_id/commit_sha")
    if isinstance(document, dict) and document.get("contract_type"):
        if not isinstance(document.get("experiment_id"), str):
            violations.append("$.experiment_id: required for every formal contract")
        contract_type = document.get("contract_type")
        required_sha_field = CONTRACT_SHA_FIELDS.get(contract_type)
        if required_sha_field and not isinstance(document.get(required_sha_field), str):
            violations.append(
                f"$.{required_sha_field}: required for {contract_type} contract"
            )
        if contract_type in OPTIONAL_IMPLEMENTATION_SHA_CONTRACTS:
            implementation_sha = document.get("implementation_commit_sha")
            if implementation_sha is not None and not isinstance(implementation_sha, str):
                violations.append(
                    "$.implementation_commit_sha: must be null or a full SHA string"
                )
    return violations


def contract_sha_format_violations(document: Any) -> list[str]:
    """Validate populated SHA fields in concrete formal contracts."""
    if not isinstance(document, dict) or not document.get("contract_type"):
        return []
    violations: list[str] = []
    contract_type = document.get("contract_type")
    fields: list[str] = []
    required = CONTRACT_SHA_FIELDS.get(contract_type)
    if required:
        fields.append(required)
    if contract_type in OPTIONAL_IMPLEMENTATION_SHA_CONTRACTS:
        fields.append("implementation_commit_sha")
    for field in fields:
        value = document.get(field)
        if field == "implementation_commit_sha" and value is None:
            continue
        if not isinstance(value, str) or not FULL_SHA.fullmatch(value) or value == "0" * 40:
            violations.append(f"$.{field}: must be a non-placeholder lowercase 40-character SHA")
    return violations


def governance_tier_violations(document: Any) -> list[str]:
    """Enforce fail-closed tiered-governance eligibility on experiment specs."""
    if not isinstance(document, dict) or document.get("contract_type") != "experiment_spec":
        return []
    tier = document.get("governance_tier", "standard")
    if tier not in GOVERNANCE_TIERS:
        return [f"$.governance_tier: unsupported tier {tier!r}"]
    if tier != "config_only":
        return []
    violations: list[str] = []
    if document.get("change_type") not in CONFIG_ONLY_CHANGE_TYPES:
        violations.append(
            "$.change_type: config_only governance_tier requires hyperparameter_only or config_only"
        )
    scope = document.get("scope")
    if not isinstance(scope, dict):
        violations.append("$.scope: must be an object for config_only governance_tier")
    else:
        for flag in (
            "new_features_allowed",
            "model_family_change_allowed",
            "official_evaluator_change_allowed",
            "model_or_training_source_change_allowed",
        ):
            if scope.get(flag) is not False:
                violations.append(
                    f"$.scope.{flag}: config_only governance_tier requires false"
                )
    return violations


def main() -> int:
    failures: list[str] = []

    all_json = list(json_files([
        ROOT / "governance",
        ROOT / "coordination",
        ROOT / "configs",
        ROOT / "contracts",
        ROOT / "experiments",
        ROOT / "reports",
    ]))
    for path in all_json:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            failures.append(f"{path.relative_to(ROOT)}: invalid JSON: {exc}")
            continue

        if path.is_relative_to(ROOT / "configs"):
            failures.extend(f"{path.relative_to(ROOT)}: {item}" for item in experiment_violations(document))
        failures.extend(f"{path.relative_to(ROOT)}: {item}" for item in contract_field_violations(document))
        if not path.is_relative_to(ROOT / "contracts"):
            failures.extend(
                f"{path.relative_to(ROOT)}: {item}"
                for item in contract_sha_format_violations(document)
            )
            failures.extend(
                f"{path.relative_to(ROOT)}: {item}"
                for item in governance_tier_violations(document)
            )
            failures.extend(provenance_violations(document, path.relative_to(ROOT)))

    interventions = ROOT / "governance" / "manual_interventions.jsonl"
    if interventions.exists():
        for line_number, line in enumerate(interventions.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                failures.append(f"{interventions.relative_to(ROOT)}:{line_number}: invalid JSONL: {exc}")

    task_contract_path = ROOT / "governance" / "task_contract.json"
    if task_contract_path.exists():
        try:
            task_doc = json.loads(task_contract_path.read_text(encoding="utf-8"))
            if not isinstance(task_doc, dict):
                failures.append("governance/task_contract.json: must be a JSON object")
            else:
                if task_doc.get("test_access_allowed") is not False:
                    failures.append("governance/task_contract.json: test_access_allowed must be false")
                if str(task_doc.get("evaluation_split", "")).lower() == "test":
                    failures.append("governance/task_contract.json: evaluation_split must not be test")
        except (OSError, json.JSONDecodeError) as exc:
            failures.append(f"governance/task_contract.json: invalid JSON: {exc}")

    quant_contract_path = ROOT / "governance" / "quant_task_contract.json"
    if quant_contract_path.exists():
        try:
            q_doc = json.loads(quant_contract_path.read_text(encoding="utf-8"))
            if not isinstance(q_doc, dict):
                failures.append("governance/quant_task_contract.json: must be a JSON object")
            else:
                if q_doc.get("test_access_allowed") is not False:
                    failures.append("governance/quant_task_contract.json: test_access_allowed must be false")
                if str(q_doc.get("evaluation_split", "")).lower() == "test":
                    failures.append("governance/quant_task_contract.json: evaluation_split must not be test")
        except (OSError, json.JSONDecodeError) as exc:
            failures.append(f"governance/quant_task_contract.json: invalid JSON: {exc}")

    quant_protected_path = ROOT / "governance" / "quant_protected_files.json"
    if quant_protected_path.exists():
        import hashlib as _hashlib

        try:
            qp_doc = json.loads(quant_protected_path.read_text(encoding="utf-8"))
            for item in qp_doc.get("files") or []:
                rel = str(item["path"])
                expected = str(item["sha256"]).lower()
                target = (ROOT / rel).resolve()
                if not target.is_file():
                    failures.append(f"governance/quant_protected_files.json: missing protected file {rel}")
                else:
                    actual = _hashlib.sha256(target.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                    if actual != expected:
                        failures.append(
                            f"governance/quant_protected_files.json: SHA-256 mismatch for {rel}"
                        )
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            failures.append(f"governance/quant_protected_files.json: invalid manifest: {exc}")

    toml_paths = sorted((ROOT / ".codex").rglob("*.toml"))
    if toml_paths and tomllib is None:
        failures.append(".codex/*.toml: install tomli on Python < 3.11 to validate TOML files")
    for path in toml_paths if tomllib is not None else []:
        try:
            with path.open("rb") as handle:
                tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            failures.append(f"{path.relative_to(ROOT)}: invalid TOML: {exc}")

    if failures:
        print("Repository contract check failed:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1

    print(f"Repository contract check passed ({len(all_json)} JSON files plus JSONL/TOML validated).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
