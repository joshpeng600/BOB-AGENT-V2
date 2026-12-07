"""Local lightweight governed sandbox cycle (single-machine, zero GitHub/Codex required).

Preserves BOB-Agent's core safety invariants:
1. Verifies all 7 protected starter/ SHA-256 hashes before running.
2. Enforces experiment_spec contract, governance_tier eligibility, and test_access=false.
3. Executes baseline & candidate on identical frozen data snapshot, seed, and budget (Role B).
4. Snapshots immutable outputs and verifies SHA-256 handoff manifest before scoring (B -> E).
5. Independently scores frozen predictions via protected starter.evaluate on valid split only (Role E).
6. Applies A's strict epsilon rule from governance/policy.json and records real wall_time telemetry.
"""
from __future__ import annotations

import csv
import importlib
import time
from pathlib import Path
from typing import Any

from tools.orchestrator.artifacts import (
    create_handoff_manifest,
    verify_handoff_manifest,
)
from tools.orchestrator.constants import CycleError
from tools.orchestrator.governance import validate_config_only_spec, validate_governance_tier
from tools.orchestrator.io_utils import load_json, sha256_file, utc_now, write_json
from tools.orchestrator.telemetry import record_step_telemetry


def _evaluate_frozen_predictions(
    prediction_csv: Path,
    valid_rows: list[Any],
) -> dict[str, float]:
    """Independent Role-E evaluation against protected starter.evaluate on valid split only."""
    starter_evaluate = importlib.import_module("starter.evaluate")
    scores: list[float] = []
    with prediction_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["row_id", "user_id", "video_id", "score"]:
            raise CycleError(f"invalid prediction header in {prediction_csv}")
        for expected_idx, row in enumerate(reader):
            if int(row["row_id"]) != expected_idx:
                raise CycleError(f"row_id misalignment at {expected_idx}")
            official = valid_rows[expected_idx]
            if row["user_id"] != str(official[1]) or row["video_id"] != str(official[2]):
                raise CycleError(f"user/video identity mismatch at row {expected_idx}")
            scores.append(float(row["score"]))
    if len(scores) != len(valid_rows):
        raise CycleError(
            f"prediction row count {len(scores)} does not match valid split {len(valid_rows)}"
        )
    users = [row[1] for row in valid_rows]
    labels = [row[6] for row in valid_rows]
    raw_metrics = starter_evaluate.evaluate(users, labels, scores)
    return {
        key: float(val.item() if hasattr(val, "item") else val)
        for key, val in raw_metrics.items()
    }


def _verify_protected_starter(repo: Path) -> None:
    registry = load_json(repo / "governance" / "protected_files.json")
    entries = registry.get("files")
    if not isinstance(entries, list) or not entries:
        raise CycleError("governance/protected_files.json has no pinned entries")
    for entry in entries:
        rel = str(entry.get("path", ""))
        expected = str(entry.get("sha256", "")).lower()
        target = repo / rel
        if not target.is_file():
            raise CycleError(f"protected file missing: {rel}")
        if len(expected) != 64 or sha256_file(target) != expected:
            raise CycleError(f"protected file SHA-256 mismatch: {rel}")


def run_local_sandbox_cycle(
    repo: Path,
    *,
    experiment_spec_path: Path,
    baseline_config_path: Path,
    candidate_config_path: Path,
    data_dir: Path,
    runtime_root: Path,
    seed: int = 0,
    max_batches: int | None = 1,
    allow_real_valid: bool = False,
) -> dict[str, Any]:
    """Execute one complete local A -> B -> E -> A governed sandbox cycle."""
    from tools.run_experiment import _capture_data_snapshot, _execute_bound_snapshot
    from tools.validate_contract import validate_contract

    t_start = time.monotonic()

    # 1. Hard protected-file check (all 7 starter/ files)
    _verify_protected_starter(repo)

    # 2. Validate contracts & governance tier (Role A pre-check)
    spec = load_json(experiment_spec_path)
    validate_contract("experiment-spec", spec)
    tier = validate_governance_tier(spec.get("governance_tier", "standard"))
    if tier == "config_only":
        validate_config_only_spec(spec)
    if spec.get("task", {}).get("test_access_allowed") is not False:
        raise CycleError("sandbox cycle forbids test access")

    experiment_id = str(spec["experiment_id"])
    baseline_cfg = load_json(baseline_config_path)
    candidate_cfg = load_json(candidate_config_path)
    policy = load_json(repo / "governance" / "policy.json")
    epsilon = float(policy["epsilon"])

    synthetic_smoke = not allow_real_valid
    mode = "valid-only"
    if synthetic_smoke and max_batches is None:
        raise CycleError(
            "sandbox synthetic mode requires --max-batches; pass --allow-real-valid for full valid-only run"
        )

    sandbox_runtime = runtime_root / f"sandbox_{experiment_id}"
    sandbox_runtime.mkdir(parents=True, exist_ok=True)
    record_step_telemetry(
        sandbox_runtime,
        experiment_id=experiment_id,
        role="A",
        status="COMPLETED",
        wall_time_seconds=time.monotonic() - t_start,
        governance_tier=tier,
        mode="local_sandbox",
    )

    # 3. Role B execution (baseline & candidate on identical frozen data snapshot)
    t_b = time.monotonic()
    data_snapshot = _capture_data_snapshot(data_dir)
    outputs: dict[str, dict[str, Any]] = {}
    for variant, cfg in (("baseline", baseline_cfg), ("candidate", candidate_cfg)):
        out_dir = sandbox_runtime / f"b_{variant}"
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs[variant] = _execute_bound_snapshot(
            spec=spec,
            config=cfg,
            variant=variant,
            data_dir=data_dir,
            output_dir=out_dir,
            seed=seed,
            max_batches=max_batches,
            mode=mode,
            data_snapshot=data_snapshot,
            synthetic_smoke=synthetic_smoke,
        )
    b_wall = time.monotonic() - t_b
    record_step_telemetry(
        sandbox_runtime,
        experiment_id=experiment_id,
        role="B",
        status="COMPLETED",
        wall_time_seconds=b_wall,
        governance_tier=tier,
        mode="local_sandbox",
    )

    # 4. Immutable SHA-256 handoff manifest B -> E
    handoff_manifest = create_handoff_manifest(
        sandbox_runtime,
        experiment_id=experiment_id,
        recipient="E",
        artifact_paths=[
            outputs["baseline"]["prediction_path"],
            outputs["candidate"]["prediction_path"],
        ],
        local_read_only_access=True,
    )
    verify_handoff_manifest(handoff_manifest, expected_recipient="E")

    # 5. Independent Role E evaluation on frozen valid predictions only
    t_e = time.monotonic()
    starter_data = importlib.import_module("starter.data")
    splits = starter_data.load(str(data_dir))
    if splits.get("test"):
        raise CycleError("sandbox data unexpectedly contained held-out test rows")
    valid_rows = splits["valid"]

    eval_metrics: dict[str, dict[str, float]] = {}
    for variant in ("baseline", "candidate"):
        pred_path = Path(outputs[variant]["prediction_path"])
        if sha256_file(pred_path) != outputs[variant]["prediction_hash"]:
            raise CycleError(f"{variant} prediction hash changed before E evaluation")
        eval_metrics[variant] = _evaluate_frozen_predictions(pred_path, valid_rows)

    e_wall = time.monotonic() - t_e
    record_step_telemetry(
        sandbox_runtime,
        experiment_id=experiment_id,
        role="E",
        status="COMPLETED",
        wall_time_seconds=e_wall,
        governance_tier=tier,
        mode="local_sandbox",
    )

    # 6. Role A strict decision
    baseline_primary = eval_metrics["baseline"]["primary"]
    candidate_primary = eval_metrics["candidate"]["primary"]
    delta = candidate_primary - baseline_primary
    strict_pass = delta > epsilon
    decision = "ACCEPT" if strict_pass else "REJECT"
    total_wall = time.monotonic() - t_start

    record_step_telemetry(
        sandbox_runtime,
        experiment_id=experiment_id,
        role="A",
        status="COMPLETED",
        wall_time_seconds=max(0.0, total_wall - b_wall - e_wall),
        governance_tier=tier,
        mode="local_sandbox",
    )

    summary = {
        "schema_version": 1,
        "mode": "local_sandbox_synthetic" if synthetic_smoke else "local_sandbox_valid_only",
        "experiment_id": experiment_id,
        "governance_tier": tier,
        "decided_at_utc": utc_now(),
        "seed": seed,
        "max_batches": max_batches,
        "epsilon": epsilon,
        "baseline_metrics": eval_metrics["baseline"],
        "candidate_metrics": eval_metrics["candidate"],
        "baseline_primary": baseline_primary,
        "candidate_primary": candidate_primary,
        "primary_delta": delta,
        "strict_improvement_pass": strict_pass,
        "decision": decision,
        "handoff_manifest": str(handoff_manifest),
        "baseline_prediction_sha256": outputs["baseline"]["prediction_hash"],
        "candidate_prediction_sha256": outputs["candidate"]["prediction_hash"],
        "wall_time_seconds": round(total_wall, 4),
        "formal_metric_evidence": not synthetic_smoke,
        "test_access": False,
        "final_approval_created": False,
    }
    write_json(sandbox_runtime / "sandbox_decision.json", summary)
    return summary
