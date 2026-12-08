"""Pure governance state machine, tiered routing, PR policy, and ownership rules."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from tools.orchestrator.constants import (
    CONFIG_ONLY_ALLOWED_CHANGE_TYPES,
    CONFIG_ONLY_FORBIDDEN_PREFIXES,
    E_OWNED_TOOL_PATHS,
    EXPERIMENT_RE,
    GOVERNANCE_TIERS,
    PROTECTED_AUTOMERGE_PATHS,
    RELEASE_ONLY_AUTOMERGE_PATHS,
    REQUIRED_CHECKS,
    ROLES,
    TERMINAL_WORDS,
    CampaignAuthorization,
    CycleError,
)
from tools.orchestrator.io_utils import load_json


def normalize_receivers(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        tokens = [str(item) for item in value]
    else:
        tokens = re.split(r"(?:_AND_|\s*(?:/|,|\+|&)\s*)", str(value).upper())
    receivers: list[str] = []
    for token in tokens:
        token = token.strip().upper()
        if not token:
            continue
        if token not in ROLES:
            raise CycleError(f"unsupported next_receiver value: {token}")
        if token not in receivers:
            receivers.append(token)
    return receivers


def is_terminal_state(state: Mapping[str, Any]) -> bool:
    status = " ".join(
        str(state.get(key, "")).upper()
        for key in ("state", "status", "decision")
    )
    return any(word in status for word in TERMINAL_WORDS)


def next_experiment_id(experiment_id: str) -> str:
    match = EXPERIMENT_RE.fullmatch(experiment_id)
    if not match:
        raise CycleError(f"invalid experiment identifier: {experiment_id}")
    return f"exp_{int(match.group(1)) + 1:03d}"


def select_target_experiment(
    requested: str | None,
    current_experiment: Mapping[str, Any],
    current_state: Mapping[str, Any],
) -> str:
    active = str(
        current_experiment.get("experiment_id")
        or current_state.get("active_experiment_id")
        or ""
    )
    if not active:
        if not requested:
            raise CycleError("no active experiment and no --experiment supplied")
        return requested
    if not requested:
        return next_experiment_id(active) if is_terminal_state(current_experiment) else active
    if requested == active:
        return requested
    if is_terminal_state(current_experiment) and requested == next_experiment_id(active):
        return requested
    raise CycleError(
        f"requested {requested} is inconsistent with active {active} and its state"
    )


def determine_receivers(
    target: str,
    current_experiment: Mapping[str, Any],
    current_state: Mapping[str, Any],
) -> list[str]:
    active = str(current_experiment.get("experiment_id", ""))
    if target != active and is_terminal_state(current_experiment):
        return ["A"]
    return normalize_receivers(
        current_state.get("next_receiver") or current_experiment.get("next_receiver")
    )


def validate_governance_tier(value: Any) -> str:
    if value is None:
        return "standard"
    tier = str(value).strip()
    if tier not in GOVERNANCE_TIERS:
        raise CycleError(
            f"unsupported governance_tier: {tier!r} (expected one of {', '.join(GOVERNANCE_TIERS)})"
        )
    return tier


def validate_config_only_spec(spec: Mapping[str, Any]) -> None:
    """Fail-closed eligibility check for the config_only fast-track tier."""

    tier = validate_governance_tier(spec.get("governance_tier"))
    if tier != "config_only":
        raise CycleError("experiment_spec governance_tier must be 'config_only'")
    if spec.get("change_type") not in CONFIG_ONLY_ALLOWED_CHANGE_TYPES:
        raise CycleError(
            "config_only governance_tier requires change_type in "
            + ", ".join(sorted(CONFIG_ONLY_ALLOWED_CHANGE_TYPES))
        )
    scope = spec.get("scope")
    if not isinstance(scope, Mapping):
        raise CycleError("config_only governance_tier requires an experiment scope object")
    for flag in (
        "new_features_allowed",
        "model_family_change_allowed",
        "official_evaluator_change_allowed",
        "model_or_training_source_change_allowed",
    ):
        if scope.get(flag) is not False:
            raise CycleError(f"config_only governance_tier requires scope.{flag}=false")
    task = spec.get("task")
    if not isinstance(task, Mapping):
        raise CycleError("config_only governance_tier requires a task object")
    if task.get("evaluation_split") != "valid" or task.get("test_access_allowed") is not False:
        raise CycleError(
            "config_only governance_tier must remain valid-only with test_access_allowed=false"
        )


def resolve_governance_tier(
    target: str,
    current_experiment: Mapping[str, Any],
    current_state: Mapping[str, Any],
    repo: Path | None = None,
) -> str:
    """Resolve the active governance tier; defaults safely to standard."""

    active = str(
        current_experiment.get("experiment_id")
        or current_state.get("active_experiment_id")
        or ""
    )
    if target != active and is_terminal_state(current_experiment):
        return "standard"

    explicit = current_experiment.get("governance_tier")
    if explicit is None:
        explicit = current_state.get("governance_tier")

    spec: Mapping[str, Any] | None = None
    if repo is not None:
        spec_ref = (
            current_experiment.get("repository_experiment_spec")
            or current_state.get("experiment_spec_path")
            or current_experiment.get("experiment_spec")
        )
        if isinstance(spec_ref, str) and spec_ref:
            spec_path = repo / spec_ref
            if spec_path.is_file():
                candidate_spec = load_json(spec_path)
                if candidate_spec.get("experiment_id") == target:
                    spec = candidate_spec

    if explicit is None and spec is not None:
        explicit = spec.get("governance_tier")
    tier = validate_governance_tier(explicit)
    if tier == "config_only" and spec is not None:
        validate_config_only_spec(spec)
    return tier


def effective_pr_governance_tier(
    repo_tier: str,
    *,
    role: str,
    worktree: Path | None,
    experiment_id: str,
) -> str:
    """Determine the PR's governance tier without weakening ownership boundaries."""

    tier = validate_governance_tier(repo_tier)
    if tier == "config_only":
        return "config_only"
    if role != "A" or worktree is None or not worktree.is_dir():
        return "standard"
    current_exp_path = worktree / "coordination" / "current_experiment.json"
    spec_path = worktree / "experiments" / f"{experiment_id}.json"
    if not (current_exp_path.is_file() and spec_path.is_file()):
        return "standard"
    proposed_exp = load_json(current_exp_path)
    if (
        proposed_exp.get("experiment_id") != experiment_id
        or proposed_exp.get("governance_tier") != "config_only"
    ):
        return "standard"
    proposed_spec = load_json(spec_path)
    if proposed_spec.get("experiment_id") != experiment_id:
        raise CycleError(
            f"proposed spec {spec_path.name} does not match target experiment {experiment_id}"
        )
    validate_config_only_spec(proposed_spec)
    return "config_only"


def real_valid_gate_status(current_state: Mapping[str, Any]) -> str:
    stage_gates = current_state.get("stage_gates", {})
    if not isinstance(stage_gates, Mapping):
        return "MISSING"
    gate = stage_gates.get("REAL_VALID_RUN_ALLOWED", {})
    if not isinstance(gate, Mapping):
        return "MISSING"
    return str(gate.get("status", "MISSING")).upper()


def real_valid_gate_is_allowed(status: str) -> bool:
    """Recognize only the exact A-owned public-validation gate statuses."""

    return status.upper() in {
        "ALLOWED",
        "ALLOWED_EXACTLY_ONE_VALID_ONLY_PAIR",
        "ALLOWED_EXACTLY_ONE_FULL_BUDGET_VALID_ONLY_PAIR",
    }


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CycleError(f"campaign authorization {field} must be a positive integer")
    return value


def validate_campaign_authorization(
    current_state: Mapping[str, Any],
    *,
    start_experiment_id: str,
    requested_iterations: int,
    requested_role_steps: int | None,
) -> CampaignAuthorization:
    """Validate an A-owned authorization without creating or widening it."""

    raw = current_state.get("bounded_campaign_authorization")
    if not isinstance(raw, Mapping):
        raise CycleError("missing A-recorded bounded_campaign_authorization")
    if str(raw.get("status", "")).upper() != "ALLOWED":
        raise CycleError("bounded campaign authorization is not ALLOWED")
    if raw.get("data_mode") != "train_valid_only":
        raise CycleError("bounded campaign must be train_valid_only")
    if raw.get("automatic_public_valid") is not True:
        raise CycleError("bounded campaign does not authorize automatic public validation")
    if raw.get("test_access") is not False:
        raise CycleError("bounded campaign must explicitly forbid test access")
    if raw.get("final_approval_allowed") is not False:
        raise CycleError("bounded campaign must explicitly forbid final approval")

    supplied_ids = raw.get("experiment_ids")
    if not isinstance(supplied_ids, list) or not supplied_ids:
        raise CycleError("campaign authorization experiment_ids must be a non-empty list")
    experiment_ids = tuple(str(item) for item in supplied_ids)
    if len(set(experiment_ids)) != len(experiment_ids):
        raise CycleError("campaign authorization experiment_ids contains duplicates")
    for index, experiment_id in enumerate(experiment_ids):
        if not EXPERIMENT_RE.fullmatch(experiment_id):
            raise CycleError(f"invalid campaign experiment identifier: {experiment_id}")
        if index and experiment_id != next_experiment_id(experiment_ids[index - 1]):
            raise CycleError("campaign authorization experiment_ids must be consecutive")

    maximum = _positive_int(
        raw.get("max_completed_experiments"), "max_completed_experiments"
    )
    max_role_steps = _positive_int(raw.get("max_role_steps"), "max_role_steps")
    if maximum > len(experiment_ids):
        raise CycleError("campaign maximum exceeds its explicit experiment_ids")
    if requested_iterations <= 0:
        raise CycleError("--max-iterations must be a positive integer")
    if requested_iterations > maximum:
        raise CycleError("requested iterations exceed A-recorded campaign maximum")
    if start_experiment_id not in experiment_ids:
        raise CycleError("requested start experiment is outside the A-recorded campaign")
    start_index = experiment_ids.index(start_experiment_id)
    if start_index + requested_iterations > len(experiment_ids):
        raise CycleError("requested iterations exceed the authorized experiment range")
    if requested_role_steps is not None:
        if requested_role_steps <= 0:
            raise CycleError("--max-role-steps must be a positive integer")
        if requested_role_steps > max_role_steps:
            raise CycleError("requested role steps exceed A-recorded campaign maximum")

    raw_tiers = raw.get("allowed_governance_tiers")
    if raw_tiers is None:
        allowed_tiers = GOVERNANCE_TIERS
    else:
        if not isinstance(raw_tiers, list) or not raw_tiers:
            raise CycleError(
                "campaign authorization allowed_governance_tiers must be a non-empty list"
            )
        normalized_tiers: list[str] = []
        for item in raw_tiers:
            tier = validate_governance_tier(item)
            if tier not in normalized_tiers:
                normalized_tiers.append(tier)
        allowed_tiers = tuple(normalized_tiers)

    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"))
    return CampaignAuthorization(
        experiment_ids=experiment_ids,
        max_completed_experiments=maximum,
        max_role_steps=max_role_steps,
        automatic_public_valid=True,
        authorization_hash=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        allowed_governance_tiers=allowed_tiers,
    )


def completed_experiment_ids(records: Sequence[Mapping[str, Any]]) -> set[str]:
    return {
        str(record["experiment_id"])
        for record in records
        if record.get("record_type") == "experiment_decision"
        and isinstance(record.get("experiment_id"), str)
        and EXPERIMENT_RE.fullmatch(str(record["experiment_id"]))
    }


def repository_progress_fingerprint(repo: Path) -> str:
    """Hash only A-owned routing/decision state used to authorize the next step."""

    digest = hashlib.sha256()
    for relative in (
        "coordination/current_experiment.json",
        "coordination/current_state.json",
        "coordination/experiment_history.jsonl",
    ):
        path = repo / relative
        if not path.is_file():
            raise CycleError(f"missing campaign progress file: {relative}")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def consecutive_no_improve_limit(repo: Path) -> int:
    policy = load_json(repo / "governance" / "policy.json")
    return _positive_int(
        policy.get("consecutive_no_improve"), "policy consecutive_no_improve"
    )


def current_no_improve_count(current_state: Mapping[str, Any]) -> int:
    value = current_state.get("consecutive_no_improve", 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CycleError("current consecutive_no_improve must be a non-negative integer")
    return value


def role_owns_path(
    role: str,
    path: str,
    *,
    governance_tier: str = "standard",
) -> bool:
    """Conservative auto-merge allowlist derived from AGENTS.md ownership."""

    tier = validate_governance_tier(governance_tier)
    if path.startswith(f"coordination/inbox/{role}/"):
        return True
    if role == "A":
        if (
            tier == "config_only"
            and path.startswith("configs/candidates/")
            and path.endswith(".json")
            and "/" not in path[len("configs/candidates/") :]
        ):
            return True
        return (
            path == "AGENTS.md"
            or path == "README.md"
            or path.startswith("governance/")
            or path.startswith(".github/")
            or path.startswith(".codex/")
            or path.startswith("experiments/")
            or path.startswith("configs/approved/")
            or path.startswith("coordination/iterations/")
            or path.startswith("reports/decisions/")
            or path.startswith("docs/")
            or path
            in {
                "coordination/current_state.json",
                "coordination/current_experiment.json",
                "coordination/experiment_history.jsonl",
            }
        )
    if role == "B":
        return (
            path.startswith("tests/")
            or path.startswith("contracts/")
            or path.startswith("scripts/")
            or (path.startswith("tools/") and path not in E_OWNED_TOOL_PATHS)
            or path.startswith("reports/bootstrap/")
        )
    if role == "C":
        return path.startswith("src/data/")
    if role == "D":
        return (
            path.startswith("src/models/")
            or path.startswith("src/training/")
            or path.startswith("configs/candidates/")
        )
    if role == "E":
        return (
            path.startswith("evaluation/")
            or path in E_OWNED_TOOL_PATHS
            or path.startswith("reports/evaluation/")
            or path.startswith("coordination/results/")
        )
    return False


def assess_pr(
    pr: Mapping[str, Any],
    *,
    expected_head_sha: str | None = None,
    expected_role: str | None = None,
    governance_tier: str = "standard",
) -> tuple[bool, list[str]]:
    tier = validate_governance_tier(governance_tier)
    reasons: list[str] = []
    if pr.get("state") != "OPEN":
        reasons.append(f"PR state is {pr.get('state')}, not OPEN")
    if pr.get("mergeable") != "MERGEABLE":
        reasons.append(f"PR mergeable is {pr.get('mergeable')}")
    files = {
        str(item.get("path", ""))
        for item in pr.get("files", [])
        if isinstance(item, Mapping)
    }
    unsafe = sorted(
        path
        for path in files
        if path.startswith("starter/")
        or path in PROTECTED_AUTOMERGE_PATHS
        or path in RELEASE_ONLY_AUTOMERGE_PATHS
        or "/final_approval" in path
    )
    if unsafe:
        reasons.append("protected paths require human review: " + ", ".join(unsafe))
    if tier == "config_only":
        forbidden_code = sorted(
            path
            for path in files
            if path.startswith(CONFIG_ONLY_FORBIDDEN_PREFIXES)
        )
        if forbidden_code:
            reasons.append(
                "config_only tier forbids source/data code changes: "
                + ", ".join(forbidden_code)
            )
    if expected_role is not None:
        ownership_conflicts = sorted(
            path
            for path in files
            if not role_owns_path(expected_role, path, governance_tier=tier)
        )
        if ownership_conflicts:
            reasons.append(
                f"role {expected_role} does not own changed paths: "
                + ", ".join(ownership_conflicts)
            )
    if expected_head_sha is not None and pr.get("headRefOid") != expected_head_sha:
        reasons.append(
            "PR head does not match dispatched role commit: "
            f"expected {expected_head_sha}, observed {pr.get('headRefOid', 'MISSING')}"
        )
    checks = pr.get("statusCheckRollup", [])
    observed: dict[str, str] = {}
    for check in checks if isinstance(checks, list) else []:
        if not isinstance(check, Mapping):
            continue
        workflow = check.get("workflowName")
        name = check.get("name") or check.get("context")
        full = f"{workflow} / {name}" if workflow and name else str(name or workflow or "")
        observed[full] = str(check.get("conclusion") or check.get("state") or "")
    for required in sorted(REQUIRED_CHECKS):
        if observed.get(required) != "SUCCESS":
            reasons.append(
                f"required check not successful: {required}={observed.get(required, 'MISSING')}"
            )
    return not reasons, reasons


def parse_pr_number(pr_url: Any) -> int | None:
    if not isinstance(pr_url, str):
        return None
    match = re.search(r"/pull/(\d+)(?:$|[/?#])", pr_url)
    return int(match.group(1)) if match else None


def next_campaign_receivers(
    *,
    role: str,
    queued_after_role: Sequence[str],
    reported_receivers: Sequence[str],
    progress_changed: bool,
) -> list[str]:
    """Route role evidence through A without trusting non-A roles to edit A state."""

    if role == "A" and not progress_changed:
        raise CycleError("A integration did not advance canonical campaign state")
    if queued_after_role:
        return list(queued_after_role)
    if not progress_changed and role == "B" and reported_receivers:
        return list(reported_receivers)
    if not progress_changed and role != "A":
        return ["A"]
    return []


def parse_seeds(
    raw: str | Sequence[int] | None, *, fallback_seed: int = 0
) -> tuple[int, ...]:
    """Parse a comma-separated string or int sequence of unique non-negative seeds."""
    if raw is None:
        items: list[Any] = [fallback_seed]
    elif isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if not parts:
            raise CycleError("seeds specification must not be empty")
        items = parts
    else:
        items = list(raw)
        if not items:
            raise CycleError("seeds specification must not be empty")

    parsed: list[int] = []
    seen: set[int] = set()
    for item in items:
        if isinstance(item, bool):
            raise CycleError(f"invalid seed value: {item!r}")
        try:
            seed = int(item)
        except (TypeError, ValueError) as exc:
            raise CycleError(f"invalid integer seed: {item!r}") from exc
        if seed < 0:
            raise CycleError(f"seed must be non-negative, got {seed}")
        if seed in seen:
            raise CycleError(f"duplicate seed in multi-seed list: {seed}")
        seen.add(seed)
        parsed.append(seed)
    return tuple(parsed)


def _mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    if n <= 1:
        return mean, 0.0
    variance = sum((x - mean) ** 2 for x in values) / n
    return mean, math.sqrt(variance)


def evaluate_multi_seed_decision(
    per_seed_results: Sequence[Mapping[str, Any]],
    *,
    epsilon: float,
    require_no_seed_regression: bool = True,
) -> dict[str, Any]:
    """Aggregate per-seed baseline/candidate primary scores with strict promotion rules."""
    if not per_seed_results:
        raise CycleError("multi-seed evaluation requires at least one seed result")
    if epsilon < 0:
        raise CycleError("epsilon must be non-negative")

    baselines: list[float] = []
    candidates: list[float] = []
    deltas: list[float] = []
    normalized_per_seed: list[dict[str, Any]] = []

    for item in per_seed_results:
        seed = int(item["seed"])
        base = float(item["baseline_primary"])
        cand = float(item["candidate_primary"])
        if not (math.isfinite(base) and math.isfinite(cand)):
            raise CycleError(f"non-finite primary score for seed {seed}")
        delta = cand - base
        baselines.append(base)
        candidates.append(cand)
        deltas.append(delta)
        normalized_per_seed.append(
            {
                "seed": seed,
                "baseline_primary": base,
                "candidate_primary": cand,
                "primary_delta": delta,
                "seed_non_regressing": delta >= 0.0,
            }
        )

    base_mean, base_std = _mean_and_std(baselines)
    cand_mean, cand_std = _mean_and_std(candidates)
    delta_mean, delta_std = _mean_and_std(deltas)
    min_delta = min(deltas)
    max_delta = max(deltas)

    mean_improvement_pass = delta_mean > epsilon
    no_seed_regression = min_delta >= 0.0
    strict_pass = mean_improvement_pass and (
        no_seed_regression if require_no_seed_regression else True
    )
    return {
        "seed_count": len(normalized_per_seed),
        "seeds": [row["seed"] for row in normalized_per_seed],
        "per_seed": normalized_per_seed,
        "epsilon": float(epsilon),
        "require_no_seed_regression": bool(require_no_seed_regression),
        "baseline_primary": base_mean,
        "baseline_primary_mean": base_mean,
        "baseline_primary_std": base_std,
        "candidate_primary": cand_mean,
        "candidate_primary_mean": cand_mean,
        "candidate_primary_std": cand_std,
        "primary_delta": delta_mean,
        "primary_delta_mean": delta_mean,
        "primary_delta_std": delta_std,
        "min_seed_delta": min_delta,
        "max_seed_delta": max_delta,
        "mean_improvement_pass": mean_improvement_pass,
        "no_seed_regression": no_seed_regression,
        "strict_improvement_pass": strict_pass,
        "decision": "ACCEPT" if strict_pass else "REJECT",
    }
