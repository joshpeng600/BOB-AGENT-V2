#!/usr/bin/env python3
"""Environment, dataset, experiment contract, and platform readiness check for BOB-AGENT-V2."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import list_models, optional_plugins_status
from src.quant.integrity import verify_quant_protected_files
from tools.common import (
    OFFICIAL_LOG_FILES,
    REQUIRED_STATIC_FILES,
    ValidationError,
    read_json,
)
from tools.orchestrator.artifact_store import artifact_stores_status
from tools.orchestrator.backends import agent_backends_status
from tools.orchestrator.task_plugin import load_task_contract
from tools.preflight import inspect_data
from tools.validate_contract import validate_contract
from tools.verify_protected_files import DEFAULT_MANIFEST, _entries as protected_entries, verify as verify_manifest


DEFAULT_SPEC = "experiments/exp_003.json"


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def check_data_readiness(data_dir: Path) -> dict[str, Any]:
    """Inspect whether official KuaiRand train/valid development CSVs are present and clean."""

    required = [*OFFICIAL_LOG_FILES, *REQUIRED_STATIC_FILES]
    resolved = data_dir.resolve()
    exists = resolved.is_dir()
    present = [name for name in required if (resolved / name).is_file()] if exists else []
    missing = [name for name in required if name not in present]
    result: dict[str, Any] = {
        "data_dir": str(resolved),
        "exists": exists,
        "ready": False,
        "required_files": required,
        "present_files": present,
        "missing_files": missing,
        "test_access": False,
    }
    if not exists or missing:
        result["reason"] = (
            "data directory not found"
            if not exists
            else f"missing required KuaiRand files: {', '.join(missing)}"
        )
        return result

    try:
        preflight = inspect_data(resolved)
        result["ready"] = True
        result["preflight"] = {
            "dev_max_date": preflight.get("dev_max_date"),
            "train_rows": preflight.get("train_rows"),
            "valid_rows": preflight.get("valid_rows"),
            "data_hash": preflight.get("data_hash"),
        }
    except Exception as exc:  # pragma: no cover - defensive around corrupted real CSVs
        result["ready"] = False
        result["reason"] = f"preflight failed: {exc}"
    return result


def check_experiment_spec_readiness(repo_root: Path, spec_rel: str) -> dict[str, Any]:
    """Validate an experiment spec and confirm its baseline & candidate configs exist."""

    spec_path = (repo_root / spec_rel).resolve()
    if not spec_path.is_file():
        return {"spec_path": spec_rel, "ready": False, "error": f"missing spec: {spec_rel}"}
    try:
        spec = read_json(spec_path)
        validate_contract("experiment_spec", spec)
        baseline_rel = str(spec["baseline"]["approved_config"])
        candidate_rel = str(spec["implementation_config"])
        baseline_cfg = read_json(repo_root / baseline_rel)
        candidate_cfg = read_json(repo_root / candidate_rel)
        if candidate_cfg.get("objective", {}).get("name") != spec.get("objective"):
            raise ValidationError("candidate config objective does not match experiment spec")
        return {
            "spec_path": spec_rel,
            "experiment_id": spec["experiment_id"],
            "status": spec["status"],
            "governance_tier": spec.get("governance_tier", "standard"),
            "objective": spec.get("objective"),
            "seeds": spec.get("seeds", [0]),
            "baseline_config": baseline_rel,
            "baseline_objective": baseline_cfg.get("objective", {}).get("name"),
            "candidate_config": candidate_rel,
            "candidate_objective": candidate_cfg.get("objective", {}).get("name"),
            "test_access_allowed": spec["task"]["test_access_allowed"],
            "ready": True,
        }
    except Exception as exc:
        return {"spec_path": spec_rel, "ready": False, "error": str(exc)}


def collect_env_readiness(
    repo_root: Path,
    *,
    data_dir: Path | None = None,
    spec_rel: str = DEFAULT_SPEC,
) -> dict[str, Any]:
    """Build a complete, secret-free readiness report for BOB-AGENT-V2."""

    repo_root = repo_root.resolve()
    target_data_dir = data_dir if data_dir is not None else (repo_root / "data")

    protected_ok = True
    protected_error: str | None = None
    protected_count = 0
    try:
        manifest_path = repo_root / DEFAULT_MANIFEST
        entries = protected_entries(read_json(manifest_path))
        failures = verify_manifest(manifest_path, repo_root)
        protected_count = len(entries) - len(failures)
        if failures:
            protected_ok = False
            protected_error = "; ".join(failures)
    except Exception as exc:
        protected_ok = False
        protected_error = str(exc)

    task_contract = load_task_contract(repo_root)
    data_report = check_data_readiness(target_data_dir)
    spec_report = check_experiment_spec_readiness(repo_root, spec_rel)
    backends = agent_backends_status()
    stores = artifact_stores_status()
    optional_plugins = optional_plugins_status()

    python_deps = {
        "python_version": sys.version.split()[0],
        "numpy": _module_available("numpy"),
        "pytest": _module_available("pytest"),
        "lightgbm": _module_available("lightgbm"),
        "torch": _module_available("torch"),
    }

    next_commands: list[str] = []
    if spec_report.get("ready"):
        exp_id = spec_report["experiment_id"]
        seeds_arg = ",".join(str(s) for s in spec_report.get("seeds", [0]))
        next_commands.append(
            f"python3 tools/run_agent_cycle.py --action sandbox-run "
            f"--experiment-spec {spec_rel} "
            f"--baseline-config {spec_report['baseline_config']} "
            f"--candidate-config {spec_report['candidate_config']} "
            f"--data-dir <SYNTHETIC_OR_DEV_DATA_DIR> --seeds {seeds_arg} --max-batches 1"
        )
        next_commands.append(
            f"python3 tools/run_experiment.py --experiment-spec {spec_rel} "
            f"--config {spec_report['candidate_config']} --data-dir data "
            f"--output-dir artifacts/{exp_id} --seed 0 --mode valid-only"
        )

    quant_protected = verify_quant_protected_files(repo_root)
    return {
        "repo_root": str(repo_root),
        "test_access": False,
        "protected_files": {
            "all_ok": protected_ok,
            "verified_count": protected_count,
            "error": protected_error,
        },
        "quant_protected_files": quant_protected,
        "task_contract": {
            "task_id": task_contract.task_id,
            "evaluation_split": task_contract.evaluation_split,
            "test_access_allowed": task_contract.test_access_allowed,
        },
        "data": data_report,
        "experiment_spec": spec_report,
        "platform": {
            "agent_backends": backends,
            "artifact_stores": stores,
            "registered_models": list_models(),
            "optional_ml_plugins": optional_plugins,
            "python_dependencies": python_deps,
        },
        "next_commands": next_commands,
    }


def _format_human(report: dict[str, Any]) -> str:
    lines = [
        "=== BOB-AGENT-V2 Environment & Experiment Readiness ===",
        f"Protected starter files : {'PASS' if report['protected_files']['all_ok'] else 'FAIL'} "
        f"({report['protected_files']['verified_count']} files)",
        f"Protected quant files   : {'PASS' if report['quant_protected_files']['all_ok'] else 'FAIL'} "
        f"({report['quant_protected_files']['verified_count']}/{report['quant_protected_files']['total_count']} files)",
        f"Task contract           : {report['task_contract']['task_id']} "
        f"(split={report['task_contract']['evaluation_split']}, test_access={report['task_contract']['test_access_allowed']})",
    ]
    spec = report["experiment_spec"]
    if spec.get("ready"):
        lines.append(
            f"Experiment spec         : READY ({spec['experiment_id']}, tier={spec['governance_tier']}, "
            f"objective={spec['objective']}, seeds={spec['seeds']})"
        )
    else:
        lines.append(f"Experiment spec         : NOT READY ({spec.get('error')})")

    data = report["data"]
    lines.append(
        f"KuaiRand real data      : {'READY' if data['ready'] else 'MISSING/NOT READY'} "
        f"({data['data_dir']})"
    )
    if not data["ready"] and data.get("reason"):
        lines.append(f"  -> {data['reason']}")

    backends = report["platform"]["agent_backends"]
    backend_summary = ", ".join(
        f"{name}={'OK' if info.get('available') else 'missing'}"
        for name, info in sorted(backends.items())
    )
    lines.append(f"Agent backends          : {backend_summary}")

    stores = report["platform"]["artifact_stores"]
    store_summary = ", ".join(
        f"{name}={'OK' if info.get('available') else 'missing'}"
        for name, info in sorted(stores.items())
    )
    lines.append(f"Artifact stores         : {store_summary}")

    deps = report["platform"]["python_dependencies"]
    lines.append(
        f"Python deps (v{deps['python_version']})   : "
        f"numpy={'OK' if deps['numpy'] else 'missing'}, "
        f"lightgbm={'OK' if deps['lightgbm'] else 'optional'}, "
        f"torch={'OK' if deps['torch'] else 'optional'}"
    )
    if report["next_commands"]:
        lines.append("Next commands:")
        for cmd in report["next_commands"]:
            lines.append(f"  $ {cmd}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check BOB-AGENT-V2 environment & data readiness.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory holding KuaiRand CSVs (default: ./data)")
    parser.add_argument("--experiment-spec", default=DEFAULT_SPEC, help="Experiment spec relative path")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    report = collect_env_readiness(repo_root, data_dir=args.data_dir, spec_rel=args.experiment_spec)
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_format_human(report))
    return 0 if (report["protected_files"]["all_ok"] and report["experiment_spec"].get("ready")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
