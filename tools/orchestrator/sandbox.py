"""Local lightweight governed sandbox cycle (single-machine, zero GitHub/Codex required).

Preserves BOB-Agent's core safety invariants:
1. Verifies all 7 protected starter/ SHA-256 hashes before running.
2. Enforces experiment_spec contract, governance_tier eligibility, and test_access=false.
3. Executes baseline & candidate across one or more seeds on identical frozen data snapshot (Role B).
4. Snapshots immutable outputs and verifies SHA-256 handoff manifest before scoring (B -> E).
5. Independently scores frozen predictions via protected starter.evaluate on valid split only (Role E).
6. Applies A's strict multi-seed epsilon & non-regression rules from governance/policy.json and
   records real wall_time telemetry.
"""
from __future__ import annotations

import csv
import importlib
import time
from pathlib import Path
from typing import Any, Sequence

from tools.orchestrator.artifacts import (
    create_handoff_manifest,
    verify_handoff_manifest,
)
from tools.orchestrator.constants import CycleError
from tools.orchestrator.governance import (
    evaluate_multi_seed_decision,
    parse_seeds,
    validate_config_only_spec,
    validate_governance_tier,
)
from tools.orchestrator.io_utils import load_json, sha256_file, utc_now, write_json
from tools.orchestrator.task_plugin import TaskAdapter, get_task_adapter, load_task_contract
from tools.orchestrator.telemetry import record_step_telemetry


def _resolve_task_adapter(repo: Path) -> tuple[str, TaskAdapter, tuple[str, ...]]:
    """Resolve the active TaskAdapter and prediction schema from governance/task_contract.json."""
    contract_path = repo / "governance" / "task_contract.json"
    if contract_path.is_file():
        contract = load_task_contract(repo)
        return contract.task_id, get_task_adapter(contract.task_id), contract.prediction_columns
    adapter = get_task_adapter("kuairand_within_user_ranking")
    return adapter.adapter_id, adapter, ("row_id", "user_id", "video_id", "score")


def _evaluate_frozen_predictions(
    prediction_csv: Path,
    valid_rows: list[Any],
    *,
    adapter: TaskAdapter | None = None,
    prediction_columns: Sequence[str] = ("row_id", "user_id", "video_id", "score"),
) -> dict[str, float]:
    """Independent Role-E evaluation via the active TaskAdapter on valid split only."""
    active_adapter = adapter or get_task_adapter("kuairand_within_user_ranking")
    expected_columns = list(prediction_columns)
    scores: list[float] = []
    with prediction_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != expected_columns:
            raise CycleError(f"invalid prediction header in {prediction_csv}")
        for expected_idx, row in enumerate(reader):
            if int(row["row_id"]) != expected_idx:
                raise CycleError(f"row_id misalignment at {expected_idx}")
            official = valid_rows[expected_idx]
            if (
                expected_columns == ["row_id", "user_id", "video_id", "score"]
                and (row["user_id"] != str(official[1]) or row["video_id"] != str(official[2]))
            ):
                raise CycleError(f"user/video identity mismatch at row {expected_idx}")
            scores.append(float(row["score"]))
    if len(scores) != len(valid_rows):
        raise CycleError(
            f"prediction row count {len(scores)} does not match valid split {len(valid_rows)}"
        )
    return active_adapter.evaluate_validation(valid_rows, scores)


def _config_with_seed(config: dict[str, Any], seed: int) -> dict[str, Any]:
    copied = dict(config)
    training = dict(copied.get("training", {}))
    training["seed"] = int(seed)
    copied["training"] = training
    return copied


def run_local_sandbox_cycle(
    repo: Path,
    *,
    experiment_spec_path: Path,
    baseline_config_path: Path,
    candidate_config_path: Path,
    data_dir: Path,
    runtime_root: Path,
    seed: int = 0,
    seeds: Sequence[int] | None = None,
    max_batches: int | None = 1,
    allow_real_valid: bool = False,
    require_no_seed_regression: bool | None = None,
) -> dict[str, Any]:
    """Execute one complete local A -> B -> E -> A governed sandbox cycle (single or multi-seed)."""
    from tools.run_experiment import _capture_data_snapshot, _execute_bound_snapshot
    from tools.validate_contract import validate_contract
    from tools.verify_protected_files import verify as verify_protected_manifest

    t_start = time.monotonic()

    # 1. Hard protected-file check (all 7 starter/ files) via canonical verifier
    protected_failures = verify_protected_manifest(
        repo / "governance" / "protected_files.json", repo
    )
    if protected_failures:
        raise CycleError(
            "protected-file verification failed: " + "; ".join(protected_failures)
        )

    # 2. Validate contracts & governance tier (Role A pre-check)
    spec = load_json(experiment_spec_path)
    validate_contract("experiment-spec", spec)
    tier = validate_governance_tier(spec.get("governance_tier", "standard"))
    if tier == "config_only":
        validate_config_only_spec(spec)
    if spec.get("task", {}).get("test_access_allowed") is not False:
        raise CycleError("sandbox cycle forbids test access")

    resolved_seeds = parse_seeds(seeds, fallback_seed=seed)
    experiment_id = str(spec["experiment_id"])
    baseline_cfg = load_json(baseline_config_path)
    candidate_cfg = load_json(candidate_config_path)
    policy = load_json(repo / "governance" / "policy.json")
    epsilon = float(policy["epsilon"])
    if require_no_seed_regression is None:
        require_no_seed_regression = bool(
            policy.get("multi_seed_validation", {}).get(
                "require_no_seed_regression", True
            )
        )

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

    # 3. Role B execution (baseline & candidate across all seeds on identical frozen data snapshot)
    t_b = time.monotonic()
    data_snapshot = _capture_data_snapshot(data_dir)
    outputs_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    handoff_paths: list[Path] = []
    multi_seed = len(resolved_seeds) > 1
    for current_seed in resolved_seeds:
        seed_outputs: dict[str, dict[str, Any]] = {}
        for variant, raw_cfg in (("baseline", baseline_cfg), ("candidate", candidate_cfg)):
            dir_name = f"b_seed_{current_seed}_{variant}" if multi_seed else f"b_{variant}"
            out_dir = sandbox_runtime / dir_name
            out_dir.mkdir(parents=True, exist_ok=True)
            seed_outputs[variant] = _execute_bound_snapshot(
                spec=spec,
                config=_config_with_seed(raw_cfg, current_seed),
                variant=variant,
                data_dir=data_dir,
                output_dir=out_dir,
                seed=current_seed,
                max_batches=max_batches,
                mode=mode,
                data_snapshot=data_snapshot,
                synthetic_smoke=synthetic_smoke,
            )
            handoff_paths.append(Path(seed_outputs[variant]["prediction_path"]))
        outputs_by_seed[current_seed] = seed_outputs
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

    # 4. Immutable SHA-256 handoff manifest B -> E covering all seeds & variants
    handoff_manifest = create_handoff_manifest(
        sandbox_runtime,
        experiment_id=experiment_id,
        recipient="E",
        artifact_paths=handoff_paths,
        local_read_only_access=True,
    )
    verify_handoff_manifest(handoff_manifest, expected_recipient="E")

    # 5. Independent Role E evaluation via active TaskAdapter on frozen valid predictions only
    t_e = time.monotonic()
    task_id, task_adapter, prediction_columns = _resolve_task_adapter(repo)
    splits = task_adapter.load_development_splits(data_dir)
    valid_rows = splits["valid"]

    per_seed_eval: list[dict[str, Any]] = []
    eval_metrics_by_seed: dict[int, dict[str, dict[str, float]]] = {}
    for current_seed in resolved_seeds:
        seed_metrics: dict[str, dict[str, float]] = {}
        for variant in ("baseline", "candidate"):
            pred_path = Path(outputs_by_seed[current_seed][variant]["prediction_path"])
            if sha256_file(pred_path) != outputs_by_seed[current_seed][variant]["prediction_hash"]:
                raise CycleError(
                    f"seed {current_seed} {variant} prediction hash changed before E evaluation"
                )
            seed_metrics[variant] = _evaluate_frozen_predictions(
                pred_path,
                valid_rows,
                adapter=task_adapter,
                prediction_columns=prediction_columns,
            )
        eval_metrics_by_seed[current_seed] = seed_metrics
        per_seed_eval.append(
            {
                "seed": current_seed,
                "baseline_primary": seed_metrics["baseline"]["primary"],
                "candidate_primary": seed_metrics["candidate"]["primary"],
                "baseline_metrics": seed_metrics["baseline"],
                "candidate_metrics": seed_metrics["candidate"],
                "baseline_prediction_sha256": outputs_by_seed[current_seed]["baseline"]["prediction_hash"],
                "candidate_prediction_sha256": outputs_by_seed[current_seed]["candidate"]["prediction_hash"],
            }
        )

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

    # 6. Role A strict multi-seed statistical decision
    decision_stats = evaluate_multi_seed_decision(
        per_seed_eval,
        epsilon=epsilon,
        require_no_seed_regression=require_no_seed_regression,
    )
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

    first_seed = resolved_seeds[0]
    summary = {
        "schema_version": 2,
        "mode": "local_sandbox_synthetic" if synthetic_smoke else "local_sandbox_valid_only",
        "task_id": task_id,
        "experiment_id": experiment_id,
        "governance_tier": tier,
        "decided_at_utc": utc_now(),
        "seed": first_seed,
        "seeds": list(resolved_seeds),
        "seed_count": decision_stats["seed_count"],
        "max_batches": max_batches,
        "epsilon": epsilon,
        "require_no_seed_regression": require_no_seed_regression,
        "baseline_metrics": eval_metrics_by_seed[first_seed]["baseline"],
        "candidate_metrics": eval_metrics_by_seed[first_seed]["candidate"],
        "baseline_primary": decision_stats["baseline_primary"],
        "baseline_primary_std": decision_stats["baseline_primary_std"],
        "candidate_primary": decision_stats["candidate_primary"],
        "candidate_primary_std": decision_stats["candidate_primary_std"],
        "primary_delta": decision_stats["primary_delta"],
        "primary_delta_std": decision_stats["primary_delta_std"],
        "min_seed_delta": decision_stats["min_seed_delta"],
        "max_seed_delta": decision_stats["max_seed_delta"],
        "mean_improvement_pass": decision_stats["mean_improvement_pass"],
        "no_seed_regression": decision_stats["no_seed_regression"],
        "strict_improvement_pass": decision_stats["strict_improvement_pass"],
        "decision": decision_stats["decision"],
        "per_seed": [
            {
                **stat_row,
                "baseline_metrics": eval_row["baseline_metrics"],
                "candidate_metrics": eval_row["candidate_metrics"],
                "baseline_prediction_sha256": eval_row["baseline_prediction_sha256"],
                "candidate_prediction_sha256": eval_row["candidate_prediction_sha256"],
            }
            for stat_row, eval_row in zip(decision_stats["per_seed"], per_seed_eval)
        ],
        "handoff_manifest": str(handoff_manifest),
        "baseline_prediction_sha256": outputs_by_seed[first_seed]["baseline"]["prediction_hash"],
        "candidate_prediction_sha256": outputs_by_seed[first_seed]["candidate"]["prediction_hash"],
        "wall_time_seconds": round(total_wall, 4),
        "formal_metric_evidence": not synthetic_smoke,
        "test_access": False,
        "final_approval_created": False,
    }
    write_json(sandbox_runtime / "sandbox_decision.json", summary)
    return summary
