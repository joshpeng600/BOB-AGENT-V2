#!/usr/bin/env python3
"""Safely coordinate asynchronous A-E experiment-cycle work.

This thin CLI and orchestration facade delegates pure state-machine, tiered
governance, artifact hashing, prompt building, telemetry, and local sandbox
logic to ``tools/orchestrator/`` while preserving full backwards-compatible
exports and patchable runtime hooks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.orchestrator import git_vcs as _git_vcs
from tools.orchestrator.artifact_store import (
    ArtifactStore,
    GitHubReleaseArtifactStore,
    LocalDirectoryArtifactStore,
    S3ArtifactStore,
    artifact_stores_status,
    create_artifact_store,
)
from tools.orchestrator.artifacts import (
    _verify_private_store_package,
    artifact_inventory,
    create_handoff_manifest,
    load_private_runtime_config,
    snapshot_artifacts_to_store,
    validate_campaign_data_dir,
    verify_handoff_manifest,
)
from tools.orchestrator.backends import (
    AgentBackend,
    agent_backends_status,
    get_agent_backend,
    list_agent_backends,
    parse_role_backends,
    resolve_role_backend,
)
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
    SHA_RE,
    TERMINAL_WORDS,
    CampaignAuthorization,
    CommandResult,
    CycleError,
    PrivateRuntimeConfig,
)
from tools.orchestrator.governance import (
    _positive_int,
    assess_pr,
    completed_experiment_ids,
    consecutive_no_improve_limit,
    current_no_improve_count,
    determine_receivers,
    effective_pr_governance_tier,
    evaluate_multi_seed_decision,
    is_terminal_state,
    next_campaign_receivers,
    next_experiment_id,
    normalize_receivers,
    parse_pr_number,
    parse_seeds,
    real_valid_gate_is_allowed,
    real_valid_gate_status,
    repository_progress_fingerprint,
    resolve_governance_tier,
    role_owns_path,
    select_target_experiment,
    validate_campaign_authorization,
    validate_config_only_spec,
    validate_governance_tier,
)
from tools.orchestrator.io_utils import (
    _is_within,
    experiment_comparison,
    load_json,
    parse_history,
    require_success,
    run_command,
    sha256_file,
    utc_now,
    write_json,
)
from tools.orchestrator.prompts import (
    build_codex_command,
    build_role_prompt,
    extract_session_id,
    generate_reports,
    render_status_markdown,
    validate_agent_result,
)
from tools.orchestrator.sandbox import run_local_sandbox_cycle
from tools.orchestrator.task_plugin import (
    TaskAdapter,
    TaskContract,
    get_task_adapter,
    list_task_adapters,
    load_task_contract,
    validate_task_contract,
)
from tools.orchestrator.telemetry import (
    aggregate_telemetry,
    extract_token_usage,
    record_step_telemetry,
    summarize_telemetry_log,
)


def repository_root(start: Path | None = None) -> Path:
    return _git_vcs.repository_root(start, runner=run_command)


def require_clean_worktree(repo: Path) -> str:
    return _git_vcs.require_clean_worktree(repo, runner=run_command)


def git_common_dir(worktree: Path) -> Path:
    """Return the exact writable Git metadata tree for a linked worktree."""
    return _git_vcs.git_common_dir(worktree, runner=run_command)


def git_worktree_dir(worktree: Path, common_dir: Path) -> Path:
    """Return and constrain the linked worktree's writable Git directory."""
    return _git_vcs.git_worktree_dir(worktree, common_dir, runner=run_command)


def role_command_environment() -> dict[str, str]:
    """Preserve the runner's Python environment for Codex role subprocesses."""

    environment = dict(os.environ)
    python_executable = Path(sys.executable).absolute()
    python_bin = str(python_executable.parent)
    current_path = environment.get("PATH", "")
    environment["PATH"] = (
        python_bin if not current_path else python_bin + os.pathsep + current_path
    )
    environment["BOB_AGENT_PYTHON"] = str(python_executable)
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        environment["VIRTUAL_ENV"] = str(Path(sys.prefix).absolute())
    return environment


def verify_protected(repo: Path) -> None:
    result = run_command(
        (sys.executable, "scripts/check_protected_files.py"), cwd=repo
    )
    require_success(result, "protected-file verification")


def find_codex_executable() -> str:
    candidates = ["codex.cmd", "codex"] if os.name == "nt" else ["codex"]
    for candidate in candidates:
        found = shutil.which(candidate)
        if found:
            return found
    raise CycleError("Codex CLI was not found on PATH")


def find_gh_executable() -> str:
    found = shutil.which("gh")
    if found:
        return found
    user_local = Path.home() / ".local" / "bin" / "gh"
    if user_local.is_file() and os.access(user_local, os.X_OK):
        return str(user_local)
    raise CycleError("GitHub CLI is missing; install gh and run gh auth login")


def validate_runtime_environment(repo: Path, config: PrivateRuntimeConfig) -> None:
    """Fail before dispatch if the local data, GitHub, or Codex setup is unusable."""

    require_clean_worktree(repo)
    origin = require_success(
        run_command(("git", "remote", "get-url", "origin"), cwd=repo),
        "origin remote lookup",
    )
    custom_origin = os.environ.get("BOB_AGENT_ALLOWED_ORIGIN", "").strip()
    allowed_default = re.search(
        r"(?:github\.com[:/])joshpeng600/BOB-AGENT-(?:PUBLIC|V2)(?:\.git)?$", origin
    )
    allowed_custom = bool(custom_origin and custom_origin in origin)
    if not (allowed_default or allowed_custom):
        raise CycleError(
            "continuous run must use an authorized BOB-AGENT origin remote"
        )
    find_codex_executable()
    require_success(
        run_command((sys.executable, "-c", "import numpy"), cwd=repo),
        "NumPy runtime verification",
    )
    gh = find_gh_executable()
    require_success(run_command((gh, "auth", "status"), cwd=repo), "GitHub CLI auth")
    if not os.access(config.dev_data_dir, os.R_OK | os.X_OK):
        raise CycleError(f"private dev data is not readable: {config.dev_data_dir}")
    if not os.access(config.artifact_root, os.R_OK | os.W_OK | os.X_OK):
        raise CycleError(f"private artifact root is not writable: {config.artifact_root}")
    require_success(
        run_command(
            (
                sys.executable,
                "tools/preflight.py",
                "--data-dir",
                str(config.dev_data_dir),
                "--mode",
                "experiment",
            ),
            cwd=repo,
        ),
        "private development dataset preflight",
    )


def safe_branch_name(role: str, experiment_id: str) -> str:
    return _git_vcs.safe_branch_name(role, experiment_id)


def fast_forward_to_origin_main(worktree: Path, *, label: str) -> str:
    """Refresh a clean checkout without rebasing, resetting, or rewriting history."""
    return _git_vcs.fast_forward_to_origin_main(
        worktree, label=label, runner=run_command, clean_checker=require_clean_worktree
    )


def sync_main_checkout(repo: Path) -> str:
    return _git_vcs.sync_main_checkout(
        repo, runner=run_command, clean_checker=require_clean_worktree
    )


def prepare_role_worktree(
    repo: Path, *, role: str, experiment_id: str, worktree_root: Path | None
) -> Path:
    return _git_vcs.prepare_role_worktree(
        repo,
        role=role,
        experiment_id=experiment_id,
        worktree_root=worktree_root,
        runner=run_command,
        clean_checker=require_clean_worktree,
    )


def dispatch_role(
    repo: Path,
    runtime: Path,
    *,
    role: str,
    experiment_id: str,
    gate_status: str,
    allow_real_valid: bool,
    worktree_root: Path | None,
    resume_session: str | None,
    bounded_campaign_authorized: bool = False,
    campaign_public_valid_authorized: bool = False,
    execution_timeout_seconds: int | None = None,
    data_context: str | None = None,
    handoff_context: str | None = None,
    integration_context: str | None = None,
    private_runtime_context: str | None = None,
    private_artifact_root: Path | None = None,
    governance_tier: str = "standard",
    allowed_governance_tiers: Sequence[str] = GOVERNANCE_TIERS,
    agent_backend: str = "codex",
) -> dict[str, Any]:
    backend = get_agent_backend(agent_backend)
    worktree = prepare_role_worktree(
        repo, role=role, experiment_id=experiment_id, worktree_root=worktree_root
    )
    repository_git_dir = git_common_dir(repo)
    role_git_dir = git_common_dir(worktree)
    if role_git_dir != repository_git_dir:
        raise CycleError("role worktree does not share the coordinator Git metadata")
    role_worktree_git_dir = git_worktree_dir(worktree, role_git_dir)
    role_runtime = runtime / role.lower()
    role_runtime.mkdir(parents=True, exist_ok=True)
    schema = repo / "contracts" / "agent_cycle_result.schema.json"
    last_message = role_runtime / "last_message.json"
    events = role_runtime / "events.jsonl"
    writable_dirs = (
        [role_worktree_git_dir, private_artifact_root]
        if role == "B" and private_artifact_root is not None
        else [role_worktree_git_dir]
    )
    if backend.name == "codex":
        command = build_codex_command(
            executable=find_codex_executable(),
            worktree=worktree,
            schema=schema,
            last_message=last_message,
            session_id=resume_session,
            git_metadata_dir=role_git_dir,
            additional_writable_dirs=writable_dirs,
        )
    else:
        command = backend.build_command(
            executable=backend.find_executable(),
            worktree=worktree,
            schema=schema,
            last_message=last_message,
            session_id=resume_session,
            git_metadata_dir=role_git_dir,
            additional_writable_dirs=writable_dirs,
        )
    prompt = build_role_prompt(
        role=role,
        experiment_id=experiment_id,
        gate_status=gate_status,
        allow_real_valid=allow_real_valid,
        bounded_campaign_authorized=bounded_campaign_authorized,
        campaign_public_valid_authorized=campaign_public_valid_authorized,
        data_context=data_context,
        handoff_context=handoff_context,
        integration_context=integration_context,
        private_runtime_context=private_runtime_context,
        python_executable=str(Path(sys.executable).absolute()),
        governance_tier=governance_tier,
        allowed_governance_tiers=allowed_governance_tiers,
    )
    started = time.monotonic()
    result = run_command(
        command,
        cwd=worktree,
        input_text=prompt,
        timeout_seconds=execution_timeout_seconds,
        env=role_command_environment(),
    )
    wall_time_seconds = time.monotonic() - started
    events.write_text(result.stdout, encoding="utf-8")
    session_id = backend.extract_session_id(result.stdout)
    token_usage = backend.extract_token_usage(result.stdout)
    if result.returncode != 0:
        record_step_telemetry(
            runtime,
            experiment_id=experiment_id,
            role=role,
            status="STOPPED",
            wall_time_seconds=wall_time_seconds,
            token_usage=token_usage,
            governance_tier=governance_tier,
            mode=backend.name,
        )
        write_json(
            role_runtime / "stopped_manifest.json",
            {
                "status": "STOPPED",
                "role": role,
                "experiment_id": experiment_id,
                "exit_code": result.returncode,
                "session_id": session_id,
                "wall_time_seconds": round(wall_time_seconds, 4),
                "token_usage": token_usage,
                "recorded_at_utc": utc_now(),
                "test_access": False,
            },
        )
        detail = result.stderr.strip() or "see events.jsonl"
        raise CycleError(f"Codex role execution stopped: {detail}")
    value = load_json(last_message)
    validate_agent_result(value, role=role, experiment_id=experiment_id)
    record_step_telemetry(
        runtime,
        experiment_id=experiment_id,
        role=role,
        status=str(value["status"]),
        wall_time_seconds=wall_time_seconds,
        token_usage=token_usage,
        governance_tier=governance_tier,
        mode=backend.name,
    )
    value = dict(value)
    value["session_id"] = session_id
    value["role_worktree"] = str(worktree)
    value["agent_backend"] = backend.name
    value["wall_time_seconds"] = round(wall_time_seconds, 4)
    value["token_usage"] = token_usage
    write_json(role_runtime / "result.json", value)
    return value


def load_pr(repo: Path, pr_number: int) -> dict[str, Any]:
    fields = "number,url,state,mergeable,mergeStateStatus,headRefOid,files,statusCheckRollup"
    stdout = require_success(
        run_command(
            (find_gh_executable(), "pr", "view", str(pr_number), "--json", fields),
            cwd=repo,
        ),
        "GitHub PR lookup",
    )
    value = json.loads(stdout)
    if not isinstance(value, dict):
        raise CycleError("GitHub PR response was not an object")
    return value


def watch_pr(
    repo: Path,
    *,
    pr_number: int,
    timeout_seconds: int,
    poll_seconds: int,
    auto_merge: bool,
    expected_head_sha: str | None = None,
    expected_role: str | None = None,
    governance_tier: str = "standard",
) -> dict[str, Any]:
    tier = validate_governance_tier(governance_tier)
    deadline = time.monotonic() + timeout_seconds
    while True:
        pr = load_pr(repo, pr_number)
        ready, reasons = assess_pr(
            pr,
            expected_head_sha=expected_head_sha,
            expected_role=expected_role,
            governance_tier=tier,
        )
        if ready:
            if auto_merge:
                require_success(
                    run_command(
                        (find_gh_executable(), "pr", "merge", str(pr_number), "--merge"),
                        cwd=repo,
                    ),
                    "GitHub PR merge",
                )
                pr = load_pr(repo, pr_number)
                if pr.get("state") != "MERGED":
                    return {
                        "ready": False,
                        "reasons": ["PR merge command completed but state is not MERGED"],
                        "pr": pr,
                    }
            return {"ready": True, "reasons": [], "pr": pr}
        terminal_block = any(
            reason.startswith("protected paths require human review")
            or reason.startswith("config_only tier forbids")
            or reason.startswith("role ")
            or reason.startswith("PR state is")
            or reason == "PR mergeable is CONFLICTING"
            or reason.startswith("PR head does not match")
            for reason in reasons
        )
        if terminal_block or time.monotonic() >= deadline:
            return {"ready": False, "reasons": reasons, "pr": pr}
        time.sleep(poll_seconds)


def _campaign_state_path(runtime: Path) -> Path:
    return runtime / "campaign_state.json"


def _record_campaign_stop(
    runtime: Path,
    campaign_state: dict[str, Any],
    *,
    reason: str,
    detail: str,
) -> None:
    campaign_state.update(
        {
            "status": "STOPPED",
            "stop_reason": reason,
            "stop_detail": detail,
            "updated_at_utc": utc_now(),
            "test_access": False,
            "final_approval_created": False,
        }
    )
    write_json(_campaign_state_path(runtime), campaign_state)


def _load_or_initialize_campaign_state(
    runtime: Path,
    *,
    start_experiment_id: str,
    authorized_experiment_ids: Sequence[str],
    max_iterations: int,
    max_role_steps: int,
    authorization_hash: str,
    existing_decisions: set[str],
    runtime_config_hash: str | None = None,
    campaign_data_dir: str | None = None,
    campaign_data_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    path = _campaign_state_path(runtime)
    expected_ids = list(authorized_experiment_ids)
    if path.exists():
        value = load_json(path)
        expected = {
            "start_experiment_id": start_experiment_id,
            "authorized_experiment_ids": expected_ids,
            "max_iterations": max_iterations,
            "max_role_steps": max_role_steps,
            "authorization_hash": authorization_hash,
            "runtime_config_hash": runtime_config_hash,
            "campaign_data_dir": campaign_data_dir,
            "campaign_data_manifest_sha256": campaign_data_manifest_sha256,
        }
        mismatched = [key for key, item in expected.items() if value.get(key) != item]
        if mismatched:
            raise CycleError(
                "existing campaign state does not match this invocation: "
                + ", ".join(mismatched)
            )
        if value.get("test_access") is not False:
            raise CycleError("existing campaign state does not preserve test isolation")
        return value

    if start_experiment_id in existing_decisions:
        raise CycleError(
            "start experiment was already completed; choose the next experiment or resume its existing campaign state"
        )
    value = {
        "schema_version": 1,
        "status": "RUNNING",
        "start_experiment_id": start_experiment_id,
        "authorized_experiment_ids": expected_ids,
        "max_iterations": max_iterations,
        "max_role_steps": max_role_steps,
        "role_steps_completed": 0,
        "completed_experiment_ids": [],
        "pending_receivers": [],
        "handoff_manifest": None,
        "handoff_recipient": None,
        "decisions_present_at_start": sorted(existing_decisions),
        "authorization_hash": authorization_hash,
        "runtime_config_hash": runtime_config_hash,
        "campaign_data_dir": campaign_data_dir,
        "campaign_data_manifest_sha256": campaign_data_manifest_sha256,
        "created_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "test_access": False,
        "final_approval_created": False,
    }
    write_json(path, value)
    return value


def _refresh_campaign_completion(
    campaign_state: dict[str, Any], records: Sequence[Mapping[str, Any]]
) -> list[str]:
    decided = completed_experiment_ids(records)
    initial = set(campaign_state["decisions_present_at_start"])
    completed = [
        experiment_id
        for experiment_id in campaign_state["authorized_experiment_ids"]
        if experiment_id in decided and experiment_id not in initial
    ]
    campaign_state["completed_experiment_ids"] = completed
    campaign_state["updated_at_utc"] = utc_now()
    return completed


def run_campaign(repo: Path, args: argparse.Namespace) -> int:
    """Run reviewed role PRs until the bounded goal or a truthful stop point."""

    sync_main_checkout(repo)
    verify_protected(repo)
    runtime_config = load_private_runtime_config(
        repo, getattr(args, "local_config", None)
    )
    validate_runtime_environment(repo, runtime_config)
    current_experiment = load_json(repo / "coordination" / "current_experiment.json")
    current_state = load_json(repo / "coordination" / "current_state.json")
    start_target = select_target_experiment(
        args.experiment, current_experiment, current_state
    )
    authorization = validate_campaign_authorization(
        current_state,
        start_experiment_id=start_target,
        requested_iterations=args.max_iterations,
        requested_role_steps=args.max_role_steps,
    )
    campaign_data_dir, campaign_data_manifest_sha256 = validate_campaign_data_dir(
        runtime_config.dev_data_dir
    )
    start_index = authorization.experiment_ids.index(start_target)
    authorized_ids = authorization.experiment_ids[
        start_index : start_index + args.max_iterations
    ]
    effective_role_steps = args.max_role_steps or authorization.max_role_steps
    runtime = (
        args.runtime_root.resolve()
        if args.runtime_root
        else repo / "artifacts" / "agent_cycle" / f"campaign_{start_target}"
    )
    history_path = repo / "coordination" / "experiment_history.jsonl"
    initial_records = parse_history(history_path)
    campaign_state = _load_or_initialize_campaign_state(
        runtime,
        start_experiment_id=start_target,
        authorized_experiment_ids=authorized_ids,
        max_iterations=args.max_iterations,
        max_role_steps=effective_role_steps,
        authorization_hash=authorization.authorization_hash,
        existing_decisions=completed_experiment_ids(initial_records),
        runtime_config_hash=runtime_config.fingerprint,
        campaign_data_dir=str(campaign_data_dir),
        campaign_data_manifest_sha256=campaign_data_manifest_sha256,
    )
    policy = load_json(repo / "governance" / "policy.json")
    execution_timeout = _positive_int(
        policy.get("max_single_round_seconds"), "policy max_single_round_seconds"
    )
    no_improve_limit = consecutive_no_improve_limit(repo)

    while True:
        current_experiment = load_json(
            repo / "coordination" / "current_experiment.json"
        )
        current_state = load_json(repo / "coordination" / "current_state.json")
        refreshed_authorization = validate_campaign_authorization(
            current_state,
            start_experiment_id=start_target,
            requested_iterations=args.max_iterations,
            requested_role_steps=effective_role_steps,
        )
        if refreshed_authorization.authorization_hash != authorization.authorization_hash:
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason="AUTHORIZATION_CHANGED",
                detail="A-recorded campaign authorization changed during execution",
            )
            raise CycleError("campaign authorization changed during execution")

        history_records = parse_history(history_path)
        all_decisions = completed_experiment_ids(history_records)
        active_id = str(current_experiment.get("experiment_id", ""))
        if (
            active_id in authorized_ids
            and is_terminal_state(current_experiment)
            and active_id not in all_decisions
        ):
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason="TERMINAL_DECISION_MISSING_FROM_HISTORY",
                detail=f"terminal {active_id} has no experiment_decision history record",
            )
            raise CycleError("terminal experiment is missing canonical decision history")
        completed = _refresh_campaign_completion(campaign_state, history_records)
        if len(completed) >= args.max_iterations:
            campaign_state.update(
                {
                    "status": "COMPLETED",
                    "stop_reason": "MAX_ITERATIONS_COMPLETED",
                    "updated_at_utc": utc_now(),
                    "test_access": False,
                    "final_approval_created": False,
                }
            )
            write_json(_campaign_state_path(runtime), campaign_state)
            print(json.dumps(campaign_state, indent=2, ensure_ascii=False))
            return 0
        if current_no_improve_count(current_state) >= no_improve_limit:
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason="NO_IMPROVEMENT_STOP_RULE",
                detail="policy consecutive-no-improvement limit reached",
            )
            raise CycleError("campaign reached the consecutive no-improvement stop rule")
        if campaign_state["role_steps_completed"] >= effective_role_steps:
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason="MAX_ROLE_STEPS",
                detail="A-recorded role-step bound reached",
            )
            raise CycleError("campaign reached its maximum role-step bound")

        remaining = [item for item in authorized_ids if item not in completed]
        target = remaining[0]
        select_target_experiment(target, current_experiment, current_state)
        target_runtime = runtime / "experiments" / target
        report = generate_reports(
            repo,
            target_runtime,
            target=target,
            current_experiment=current_experiment,
            current_state=current_state,
        )
        pending_receivers = normalize_receivers(campaign_state.get("pending_receivers"))
        receivers = pending_receivers or report["next_receivers"]
        if not receivers:
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason="NO_LEGAL_RECEIVER",
                detail=f"repository has no legal receiver for {target}",
            )
            raise CycleError("repository state has no legal next receiver")
        role = receivers[0]
        queued_after_role = receivers[1:]
        repo_tier = report["governance_tier"]
        if (
            target == active_id
            and repo_tier not in authorization.allowed_governance_tiers
        ):
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason="GOVERNANCE_TIER_NOT_AUTHORIZED",
                detail=(
                    f"experiment {target} governance_tier={repo_tier!r} is outside "
                    f"authorized tiers {list(authorization.allowed_governance_tiers)}"
                ),
            )
            raise CycleError(
                f"experiment governance tier {repo_tier!r} is not authorized by campaign"
            )
        gate_status = report["real_valid_gate_status"]
        campaign_public_valid = real_valid_gate_is_allowed(gate_status)
        data_context = (
            f"development_data_dir={campaign_data_dir}\n"
            f"dataset_manifest={campaign_data_dir / 'dataset_manifest.json'}\n"
            f"dataset_manifest_sha256={campaign_data_manifest_sha256}"
        )
        handoff_context: str | None = None
        handoff_manifest_value = campaign_state.get("handoff_manifest")
        if handoff_manifest_value and campaign_state.get("handoff_recipient") == role:
            handoff_path = Path(str(handoff_manifest_value))
            verify_handoff_manifest(
                handoff_path,
                expected_recipient=role,
                expected_artifact_root=runtime_config.artifact_root,
            )
            handoff_context = f"manifest={handoff_path.resolve()}"
        integration_context = None
        if role == "A" and campaign_state.get("integration_required_after_role"):
            integration_context = (
                f"previous_role={campaign_state['integration_required_after_role']}; "
                f"previous_commit={campaign_state.get('last_role_commit')}; "
                f"previous_pr={campaign_state.get('last_pr_number')}"
            )
        private_runtime_context = None
        if role in {"B", "C", "E"}:
            private_runtime_context = (
                f"dev_data_dir={runtime_config.dev_data_dir}; "
                f"artifact_root={runtime_config.artifact_root}; "
                "the data path is train/public-valid only and hidden test is forbidden"
            )
        role_backend_map = parse_role_backends(getattr(args, "role_backends", None))
        default_backend = str(getattr(args, "agent_backend", "codex") or "codex")
        selected_backend = resolve_role_backend(
            role, default_backend=default_backend, role_backends=role_backend_map
        )
        progress_before = repository_progress_fingerprint(repo)
        result = dispatch_role(
            repo,
            target_runtime,
            role=role,
            experiment_id=target,
            gate_status=gate_status,
            allow_real_valid=False,
            worktree_root=args.worktree_root,
            resume_session=None,
            bounded_campaign_authorized=True,
            campaign_public_valid_authorized=campaign_public_valid,
            execution_timeout_seconds=execution_timeout,
            data_context=data_context,
            handoff_context=handoff_context,
            integration_context=integration_context,
            private_runtime_context=private_runtime_context,
            private_artifact_root=runtime_config.artifact_root,
            governance_tier=repo_tier,
            allowed_governance_tiers=authorization.allowed_governance_tiers,
            agent_backend=selected_backend.name,
        )
        role_worktree = Path(result["role_worktree"])
        produced_head = require_clean_worktree(role_worktree)
        if produced_head != result.get("commit_sha"):
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason="ROLE_COMMIT_MISMATCH",
                detail=(
                    f"role result declared {result.get('commit_sha')} but clean worktree "
                    f"HEAD is {produced_head}"
                ),
            )
            raise CycleError("role result commit does not match its clean worktree HEAD")
        campaign_state["role_steps_completed"] += 1
        campaign_state["last_role"] = role
        campaign_state["last_role_commit"] = result.get("commit_sha")
        campaign_state["last_experiment_id"] = target
        campaign_state["updated_at_utc"] = utc_now()
        write_json(_campaign_state_path(runtime), campaign_state)

        if result["status"] != "COMPLETED":
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason=f"ROLE_{result['status']}",
                detail=str(result.get("summary", "role did not complete")),
            )
            raise CycleError(f"role {role} returned {result['status']}")
        pr_number = parse_pr_number(result.get("pr_url"))
        if pr_number is None:
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason="MISSING_PR",
                detail=f"completed role {role} did not return a reviewable PR",
            )
            raise CycleError("completed campaign role did not return a PR URL")
        pr_tier = effective_pr_governance_tier(
            repo_tier,
            role=role,
            worktree=role_worktree,
            experiment_id=target,
        )
        if pr_tier not in authorization.allowed_governance_tiers:
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason="GOVERNANCE_TIER_NOT_AUTHORIZED",
                detail=(
                    f"role {role} PR for {target} uses governance_tier={pr_tier!r}, "
                    f"outside authorized tiers {list(authorization.allowed_governance_tiers)}"
                ),
            )
            raise CycleError(
                f"PR governance tier {pr_tier!r} is not authorized by campaign"
            )
        pr_result = watch_pr(
            repo,
            pr_number=pr_number,
            timeout_seconds=max(0, args.timeout_seconds),
            poll_seconds=max(5, min(60, args.poll_seconds)),
            auto_merge=True,
            expected_head_sha=str(result["commit_sha"]),
            expected_role=role,
            governance_tier=pr_tier,
        )
        if not pr_result["ready"]:
            detail = "; ".join(pr_result["reasons"])
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason="PR_GATE_BLOCKED",
                detail=detail,
            )
            raise CycleError(f"PR gate blocked continuous campaign: {detail}")
        campaign_state["last_pr_number"] = pr_number

        sync_main_checkout(repo)
        verify_protected(repo)
        progress_after = repository_progress_fingerprint(repo)
        large_paths = [
            supplied if supplied.is_absolute() else role_worktree / supplied
            for supplied in (
                Path(path) for path in result.get("large_artifact_paths", [])
            )
        ]
        reported_receivers = normalize_receivers(result.get("next_receiver"))
        if large_paths:
            if not reported_receivers:
                _record_campaign_stop(
                    runtime,
                    campaign_state,
                    reason="ARTIFACT_RECIPIENT_MISSING",
                    detail="large artifacts have no declared recipient",
                )
                raise CycleError("large artifacts have no declared recipient")
            stored_paths = snapshot_artifacts_to_store(
                runtime_config.artifact_root,
                experiment_id=target,
                artifact_paths=large_paths,
            )
            manifest = create_handoff_manifest(
                target_runtime,
                experiment_id=target,
                recipient=reported_receivers[0],
                artifact_paths=stored_paths,
                local_read_only_access=True,
                artifact_store_root=runtime_config.artifact_root,
            )
            campaign_state["handoff_manifest"] = str(manifest.resolve())
            campaign_state["handoff_recipient"] = reported_receivers[0]

        progress_changed = progress_after != progress_before
        if role == "A" and not progress_changed:
            _record_campaign_stop(
                runtime,
                campaign_state,
                reason="NO_STATE_PROGRESS",
                detail=(
                    "A role PR merged, but canonical routing/decision state did not change"
                ),
            )
            raise CycleError("A integration did not advance canonical campaign state")

        next_pending = next_campaign_receivers(
            role=role,
            queued_after_role=queued_after_role,
            reported_receivers=reported_receivers,
            progress_changed=progress_changed,
        )

        if role == campaign_state.get("handoff_recipient"):
            campaign_state["handoff_manifest"] = None
            campaign_state["handoff_recipient"] = None
        campaign_state["pending_receivers"] = next_pending
        campaign_state["integration_required_after_role"] = (
            role if next_pending == ["A"] else None
        )
        campaign_state["updated_at_utc"] = utc_now()
        write_json(_campaign_state_path(runtime), campaign_state)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Safely coordinate asynchronous Track 2 A-E experiment cycles."
    )
    parser.add_argument("--experiment", help="target experiment, for example exp_010")
    parser.add_argument(
        "--action",
        choices=(
            "status",
            "step",
            "run",
            "watch-pr",
            "handoff",
            "artifact-pull",
            "report",
            "sandbox-run",
        ),
        default="status",
    )
    parser.add_argument("--execute", action="store_true", help="actually invoke Codex")
    parser.add_argument("--worker-role", choices=ROLES)
    parser.add_argument("--allow-real-valid", action="store_true")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=1,
        help="maximum newly completed experiments for --action run",
    )
    parser.add_argument(
        "--max-role-steps",
        type=int,
        help="optional tighter role-dispatch bound for --action run",
    )
    parser.add_argument("--auto-merge", action="store_true")
    parser.add_argument("--wait-pr", action="store_true")
    parser.add_argument("--pr", type=int, help="PR number for watch-pr")
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--recipient", choices=ROLES)
    parser.add_argument("--artifact-path", action="append", default=[])
    parser.add_argument(
        "--artifact-store-uri",
        help=(
            "optional immutable ArtifactStore URI or local path "
            "(file://..., s3://bucket/prefix, gh-release://owner/repo)"
        ),
    )
    parser.add_argument(
        "--package-ref",
        type=Path,
        help="path to published artifact package reference JSON for --action artifact-pull",
    )
    parser.add_argument(
        "--artifact-dest",
        type=Path,
        help="destination directory for --action artifact-pull",
    )
    parser.add_argument("--resume-session")
    parser.add_argument("--worktree-root", type=Path)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument(
        "--local-config",
        type=Path,
        help=(
            "absolute path to private JSON with dev_data_dir and artifact_root; "
            "required for --action run unless BOB_AGENT_LOCAL_CONFIG is set"
        ),
    )
    parser.add_argument(
        "--agent-backend",
        default="codex",
        help="default agent backend (codex, claude, gemini, http_api)",
    )
    parser.add_argument(
        "--role-backends",
        help="optional per-role backend overrides, for example A=claude,B=codex,E=gemini",
    )
    # Local lightweight sandbox-run options
    parser.add_argument("--experiment-spec", type=Path, help="experiment spec JSON for sandbox-run")
    parser.add_argument("--baseline-config", type=Path, help="baseline config JSON for sandbox-run")
    parser.add_argument("--candidate-config", type=Path, help="candidate config JSON for sandbox-run")
    parser.add_argument("--data-dir", type=Path, help="development dataset dir for sandbox-run")
    parser.add_argument("--seed", type=int, default=0, help="random seed for sandbox-run")
    parser.add_argument(
        "--seeds",
        help="comma-separated seeds for multi-seed sandbox-run, for example 0,1,2",
    )
    parser.add_argument(
        "--allow-seed-regression",
        action="store_true",
        help="allow accepting a multi-seed mean gain even if an individual seed regresses",
    )
    parser.add_argument("--max-batches", type=int, default=1, help="batch cap for sandbox-run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.action != "run" and args.local_config is not None:
            raise CycleError("--local-config is valid only with --action run")
        repo = repository_root()
        if args.action == "sandbox-run":
            for required_flag, val in (
                ("--experiment-spec", args.experiment_spec),
                ("--baseline-config", args.baseline_config),
                ("--candidate-config", args.candidate_config),
                ("--data-dir", args.data_dir),
            ):
                if val is None:
                    raise CycleError(f"sandbox-run requires {required_flag}")
            runtime = (
                args.runtime_root.resolve()
                if args.runtime_root
                else repo / "artifacts" / "agent_cycle"
            )
            summary = run_local_sandbox_cycle(
                repo,
                experiment_spec_path=args.experiment_spec.resolve(),
                baseline_config_path=args.baseline_config.resolve(),
                candidate_config_path=args.candidate_config.resolve(),
                data_dir=args.data_dir.resolve(),
                runtime_root=runtime,
                seed=args.seed,
                seeds=parse_seeds(args.seeds, fallback_seed=args.seed),
                max_batches=None if args.allow_real_valid else args.max_batches,
                allow_real_valid=args.allow_real_valid,
                require_no_seed_regression=False if args.allow_seed_regression else None,
            )
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        if args.action == "run":
            incompatible = []
            for active, flag in (
                (args.execute, "--execute"),
                (args.worker_role is not None, "--worker-role"),
                (args.allow_real_valid, "--allow-real-valid"),
                (args.auto_merge, "--auto-merge"),
                (args.wait_pr, "--wait-pr"),
                (args.pr is not None, "--pr"),
                (args.recipient is not None, "--recipient"),
                (bool(args.artifact_path), "--artifact-path"),
                (args.resume_session is not None, "--resume-session"),
            ):
                if active:
                    incompatible.append(flag)
            if incompatible:
                raise CycleError(
                    "--action run manages execution, PR merge, and resume state itself; "
                    "remove " + ", ".join(incompatible)
                )
            return run_campaign(repo, args)

        current_experiment = load_json(repo / "coordination" / "current_experiment.json")
        current_state = load_json(repo / "coordination" / "current_state.json")
        target = select_target_experiment(args.experiment, current_experiment, current_state)
        runtime = (
            args.runtime_root.resolve()
            if args.runtime_root
            else repo / "artifacts" / "agent_cycle" / target
        )
        report = generate_reports(
            repo,
            runtime,
            target=target,
            current_experiment=current_experiment,
            current_state=current_state,
        )

        if args.action in {"status", "report"}:
            print(render_status_markdown(report))
            print(f"STATUS_PATH={runtime / 'status.md'}")
            return 0

        if args.action == "handoff":
            if not args.recipient or not args.artifact_path:
                raise CycleError("handoff requires --recipient and --artifact-path")
            artifact_paths = [Path(path) for path in args.artifact_path]
            manifest = create_handoff_manifest(
                runtime,
                experiment_id=target,
                recipient=args.recipient,
                artifact_paths=artifact_paths,
            )
            if args.artifact_store_uri:
                store = create_artifact_store(args.artifact_store_uri)
                package_ref = store.publish(
                    experiment_id=target,
                    artifact_paths=artifact_paths,
                )
                ref_path = runtime / "artifact_package_ref.json"
                write_json(ref_path, package_ref)
                print(
                    f"STATUS=ARTIFACT_STORE_PUBLISHED\n"
                    f"HANDOFF_MANIFEST={manifest}\n"
                    f"ARTIFACT_STORE_BACKEND={package_ref['backend']}\n"
                    f"ARTIFACT_PACKAGE_REF={ref_path}"
                )
                return 0
            print(f"STATUS=MANUAL_TRANSFER_REQUIRED\nHANDOFF_MANIFEST={manifest}")
            return 0

        if args.action == "artifact-pull":
            if not args.artifact_store_uri or not args.package_ref or not args.artifact_dest:
                raise CycleError(
                    "artifact-pull requires --artifact-store-uri, --package-ref, and --artifact-dest"
                )
            package_ref = load_json(args.package_ref.resolve())
            store = create_artifact_store(args.artifact_store_uri)
            extracted = store.fetch(package_ref, args.artifact_dest.resolve())
            print(
                json.dumps(
                    {
                        "status": "ARTIFACT_STORE_VERIFIED",
                        "backend": store.backend_name,
                        "experiment_id": package_ref.get("experiment_id"),
                        "destination": str(extracted),
                        "test_access": False,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0

        if args.action == "watch-pr":
            if not args.pr:
                raise CycleError("watch-pr requires --pr")
            result = watch_pr(
                repo,
                pr_number=args.pr,
                timeout_seconds=max(0, args.timeout_seconds),
                poll_seconds=max(5, min(60, args.poll_seconds)),
                auto_merge=args.auto_merge,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result["ready"] else 2

        if not args.execute:
            raise CycleError("step is dry-run by default; add --execute to invoke Codex")
        require_clean_worktree(repo)
        verify_protected(repo)
        receivers = report["next_receivers"]
        if not receivers:
            raise CycleError("repository state has no legal next receiver")
        if args.worker_role:
            if args.worker_role not in receivers:
                print(
                    f"STATUS=WAITING_FOR_ROLE\nWORKER_ROLE={args.worker_role}\n"
                    f"NEXT_RECEIVERS={','.join(receivers)}"
                )
                return 0
            role = args.worker_role
        else:
            role = receivers[0]
        gate_status = report["real_valid_gate_status"]
        if args.allow_real_valid and not (
            role == "B" and real_valid_gate_is_allowed(gate_status)
        ):
            raise CycleError(
                "--allow-real-valid is valid only for B with recorded gate status ALLOWED"
            )
        role_backend_map = parse_role_backends(getattr(args, "role_backends", None))
        selected_backend = resolve_role_backend(
            role,
            default_backend=str(getattr(args, "agent_backend", "codex") or "codex"),
            role_backends=role_backend_map,
        )
        result = dispatch_role(
            repo,
            runtime,
            role=role,
            experiment_id=target,
            gate_status=gate_status,
            allow_real_valid=args.allow_real_valid,
            worktree_root=args.worktree_root,
            resume_session=args.resume_session,
            governance_tier=report["governance_tier"],
            agent_backend=selected_backend.name,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        role_worktree = Path(result["role_worktree"])
        large_paths = [
            supplied if supplied.is_absolute() else role_worktree / supplied
            for supplied in (Path(path) for path in result["large_artifact_paths"])
        ]
        if large_paths and result.get("next_receiver"):
            manifest = create_handoff_manifest(
                runtime,
                experiment_id=target,
                recipient=normalize_receivers(result["next_receiver"])[0],
                artifact_paths=large_paths,
            )
            print(f"MANUAL_TRANSFER_MANIFEST={manifest}")
            if args.artifact_store_uri:
                store = create_artifact_store(args.artifact_store_uri)
                package_ref = store.publish(
                    experiment_id=target,
                    artifact_paths=large_paths,
                )
                ref_path = runtime / "artifact_package_ref.json"
                write_json(ref_path, package_ref)
                print(f"ARTIFACT_PACKAGE_REF={ref_path}")
        pr_number = parse_pr_number(result.get("pr_url"))
        if args.wait_pr and pr_number:
            pr_tier = effective_pr_governance_tier(
                report["governance_tier"],
                role=role,
                worktree=role_worktree,
                experiment_id=target,
            )
            pr_result = watch_pr(
                repo,
                pr_number=pr_number,
                timeout_seconds=max(0, args.timeout_seconds),
                poll_seconds=max(5, min(60, args.poll_seconds)),
                auto_merge=args.auto_merge,
                expected_head_sha=str(result["commit_sha"]),
                expected_role=role,
                governance_tier=pr_tier,
            )
            print(json.dumps(pr_result, indent=2, ensure_ascii=False))
            return 0 if pr_result["ready"] else 2
        return 0
    except (CycleError, OSError, json.JSONDecodeError) as exc:
        print(f"STATUS=BLOCKED\nERROR={exc}\ntest_access=false", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
