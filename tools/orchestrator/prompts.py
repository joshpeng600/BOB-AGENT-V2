"""Role prompt construction, Codex CLI command builder, agent result validation, and reporting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from tools.orchestrator.constants import GOVERNANCE_TIERS, SHA_RE, CycleError
from tools.orchestrator.governance import (
    determine_receivers,
    normalize_receivers,
    real_valid_gate_is_allowed,
    real_valid_gate_status,
    resolve_governance_tier,
    validate_governance_tier,
)
from tools.orchestrator.io_utils import (
    experiment_comparison,
    parse_history,
    utc_now,
    write_json,
)


def build_role_prompt(
    *,
    role: str,
    experiment_id: str,
    gate_status: str,
    allow_real_valid: bool,
    bounded_campaign_authorized: bool = False,
    campaign_public_valid_authorized: bool = False,
    data_context: str | None = None,
    handoff_context: str | None = None,
    integration_context: str | None = None,
    private_runtime_context: str | None = None,
    python_executable: str | None = None,
    governance_tier: str = "standard",
    allowed_governance_tiers: Sequence[str] = GOVERNANCE_TIERS,
) -> str:
    tier = validate_governance_tier(governance_tier)
    formal_run_allowed = (
        role == "B"
        and real_valid_gate_is_allowed(gate_status)
        and (allow_real_valid or campaign_public_valid_authorized)
    )
    formal_evaluation_allowed = (
        role == "E"
        and real_valid_gate_is_allowed(gate_status)
        and campaign_public_valid_authorized
    )
    if formal_run_allowed and campaign_public_valid_authorized:
        formal_instruction = (
            "A's recorded REAL_VALID gate is ALLOWED and the invocation is inside "
            "A's bounded train-valid-only campaign. Execute only the approved "
            "valid-only run; this does not authorize hidden-test or final-release work."
        )
    elif formal_run_allowed:
        formal_instruction = (
            "A's recorded REAL_VALID gate is ALLOWED and this invocation explicitly "
            "permits B to execute only the approved valid-only run."
        )
    elif formal_evaluation_allowed:
        formal_instruction = (
            "A's bounded train-valid-only campaign and REAL_VALID gate are ALLOWED. "
            "Do not train. Independently evaluate only B's immutable approved validation "
            "artifacts; hidden-test and final-release work remain forbidden."
        )
    else:
        formal_instruction = (
            "Do not run real data training or produce formal validation metrics."
        )
    local_context = ""
    if bounded_campaign_authorized and role == "A":
        local_context += (
            "\nBounded campaign authority:\n"
            "The repository owner already authorized this exact bounded campaign. "
            "Do not request repeated per-experiment operator approval. A must still "
            "verify every recorded prerequisite before opening or consuming "
            "REAL_VALID_RUN_ALLOWED, and must stop on any governance stop condition.\n"
        )
        if "config_only" in allowed_governance_tiers:
            local_context += (
                "Tiered governance fast-track: for strictly hyperparameter/config-only "
                "experiments with zero code, data, or feature changes, A may set "
                "governance_tier='config_only', author the single-variable JSON config "
                "directly under configs/candidates/<name>.json, and route A -> B -> E -> A "
                "without C/D PR roundtrips. B execution and E evaluation remain strictly independent.\n"
            )
    if tier == "config_only":
        local_context += (
            "\nActive governance tier: config_only (fast-track A -> B -> E -> A)\n"
            "Source code edits under src/ and starter/ are strictly forbidden in this tier. "
            "Independent B valid-only execution, immutable artifact hashing, and independent E "
            "evaluation remain mandatory.\n"
        )
    if data_context:
        local_context += (
            "\nPrivate read-only development dataset (never copy into Git):\n"
            f"{data_context}\nUse only this exact path and verify the frozen manifest "
            "hash before data-dependent work.\n"
        )
    if handoff_context:
        local_context += (
            "\nPrivate read-only artifact handoff (never commit these files):\n"
            f"{handoff_context}\nVerify the manifest hashes before use.\n"
        )
    if integration_context:
        local_context += (
            "\nAutomatic A-integration context:\n"
            f"{integration_context}\nReview the merged role evidence and advance only "
            "the canonical routing state justified by it.\n"
        )
    if private_runtime_context:
        local_context += (
            "\nPrivate runtime paths (read locally; never copy into Git):\n"
            f"{private_runtime_context}\n"
        )
    if python_executable:
        local_context += (
            "\nRepository Python runtime:\n"
            f"Use {python_executable} for every Python command; do not replace it "
            "with a bare python or another interpreter. NumPy was preflighted in "
            "this exact runtime.\n"
        )
    return f"""You are Track 2 role {role} continuing {experiment_id} asynchronously.

Read AGENTS.md, .codex/agents/{role}.toml, coordination/current_state.json,
coordination/current_experiment.json, and the applicable experiment evidence.
Stay within role {role}'s write authority. Work on the already prepared role
branch, preserve user files, use a pull request, and never commit generated
data, predictions, checkpoints, credentials, or artifacts.

Safety constraints:
- Never access, compute, print, or report test labels or test metrics.
- Never use quarantined PR #25 evidence.
- Never create final approval.
- {formal_instruction}
- Small evidence may be committed through the PR. Large artifacts must remain
  local and be listed in large_artifact_paths for a private hashed handoff.
- If a prerequisite is absent, return BLOCKED instead of inventing evidence.
{local_context}

Complete only role {role}'s currently legal next step for {experiment_id}, run
the repository checks required by AGENTS.md, push the role branch, and create a
PR without merging it. Your final response must satisfy the supplied JSON
schema. Set test_access, pr_25_evidence_used, and final_approval_created false.
"""


def build_codex_command(
    *,
    executable: str,
    worktree: Path,
    schema: Path,
    last_message: Path,
    session_id: str | None = None,
    git_metadata_dir: Path | None = None,
    additional_writable_dirs: Sequence[Path] = (),
) -> list[str]:
    if session_id:
        return [
            executable,
            "exec",
            "resume",
            session_id,
            "--output-schema",
            str(schema),
            "--json",
            "-o",
            str(last_message),
            "-",
        ]
    command = [
        executable,
        "exec",
        "-c",
        "shell_environment_policy.inherit=all",
        "-c",
        "sandbox_workspace_write.network_access=true",
        "-C",
        str(worktree),
        "-s",
        "workspace-write",
    ]
    writable_dirs: list[Path] = []
    if git_metadata_dir is not None:
        writable_dirs.append(git_metadata_dir)
    writable_dirs.extend(additional_writable_dirs)
    seen: set[str] = set()
    for writable_dir in writable_dirs:
        rendered = str(writable_dir)
        if rendered in seen:
            continue
        seen.add(rendered)
        command.extend(("--add-dir", rendered))
    command.extend([
        "--output-schema",
        str(schema),
        "--json",
        "-o",
        str(last_message),
        "-",
    ])
    return command


def validate_agent_result(
    value: Mapping[str, Any], *, role: str, experiment_id: str
) -> None:
    required = {
        "status",
        "role",
        "phase",
        "experiment_id",
        "summary",
        "commit_sha",
        "pr_url",
        "small_evidence_paths",
        "large_artifact_paths",
        "next_receiver",
        "formal_metrics_produced",
        "pr_25_evidence_used",
        "final_approval_created",
        "test_access",
    }
    missing = sorted(required - set(value))
    if missing:
        raise CycleError(f"agent result is missing fields: {', '.join(missing)}")
    if value["role"] != role or value["experiment_id"] != experiment_id:
        raise CycleError("agent result role or experiment_id does not match dispatch")
    if value["status"] not in {"COMPLETED", "WAITING", "BLOCKED", "FAILED"}:
        raise CycleError(f"invalid agent status: {value['status']}")
    for field in ("test_access", "pr_25_evidence_used", "final_approval_created"):
        if value[field] is not False:
            raise CycleError(f"unsafe agent result: {field} must be false")
    if not isinstance(value["formal_metrics_produced"], bool):
        raise CycleError("agent result formal_metrics_produced must be boolean")
    if value["formal_metrics_produced"] and role != "E":
        raise CycleError("only independent evaluator E may report formal metrics")
    sha = value.get("commit_sha")
    if sha is not None and not SHA_RE.fullmatch(str(sha)):
        raise CycleError("agent result commit_sha must be a full lowercase SHA")
    for field in ("small_evidence_paths", "large_artifact_paths"):
        if not isinstance(value[field], list) or not all(
            isinstance(item, str) for item in value[field]
        ):
            raise CycleError(f"agent result {field} must be an array of paths")
        if len(value[field]) != len(set(value[field])):
            raise CycleError(f"agent result {field} must not contain duplicate paths")
    normalize_receivers(value.get("next_receiver"))


def extract_session_id(events_text: str) -> str | None:
    for line in events_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "thread.started":
            value = event.get("thread_id") or event.get("session_id")
            if isinstance(value, str) and value:
                return value
    return None


def render_status_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        f"# Agent cycle status: {report['target_experiment_id']}",
        "",
        f"- Generated: `{report['generated_at_utc']}`",
        f"- Current repository experiment: `{report['repository_experiment_id']}`",
        f"- Current champion: `{report['champion_experiment_id']}`",
        f"- Governance tier: `{report.get('governance_tier', 'standard')}`",
        f"- Next receiver(s): `{', '.join(report['next_receivers']) or 'none'}`",
        f"- REAL_VALID gate: `{report['real_valid_gate_status']}`",
        f"- Test access: `{str(report['test_access']).lower()}`",
        "",
        "## Experiment comparison",
        "",
        "| Experiment | Decision | Baseline primary | Candidate primary | Delta |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["experiment_comparison"]:
        lines.append(
            "| {experiment_id} | {decision} | {baseline_primary} | "
            "{candidate_primary} | {primary_delta} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Demo summary",
            "",
            "The coordinator reads governance state, dispatches only the legal next role, "
            "waits for reviewable PR evidence, and keeps large artifacts outside Git.",
            f"The verified champion is {report['champion_experiment_id']}; "
            "the next experiment remains uncreated until A proposes it.",
            "Hidden test was never accessed by this report or the recorded ordinary cycle.",
            "",
        ]
    )
    return "\n".join(lines)


def generate_reports(
    repo: Path,
    runtime: Path,
    *,
    target: str,
    current_experiment: Mapping[str, Any],
    current_state: Mapping[str, Any],
) -> dict[str, Any]:
    receivers = determine_receivers(target, current_experiment, current_state)
    tier = resolve_governance_tier(target, current_experiment, current_state, repo=repo)
    comparison = experiment_comparison(
        parse_history(repo / "coordination" / "experiment_history.jsonl")
    )
    report = {
        "schema_version": 1,
        "generated_at_utc": utc_now(),
        "target_experiment_id": target,
        "repository_experiment_id": current_experiment.get("experiment_id"),
        "repository_status": current_experiment.get("status"),
        "governance_tier": tier,
        "champion_experiment_id": current_experiment.get(
            "retained_champion_experiment_id",
            current_experiment.get("experiment_id"),
        ),
        "next_receivers": receivers,
        "real_valid_gate_status": real_valid_gate_status(current_state),
        "experiment_comparison": comparison,
        "manual_large_artifact_transfer": True,
        "test_access": False,
    }
    write_json(runtime / "cycle_state.json", report)
    (runtime / "status.md").write_text(
        render_status_markdown(report), encoding="utf-8"
    )
    write_json(
        runtime / "demo_summary.json",
        {
            "experiment_id": target,
            "current_status": current_experiment.get("status"),
            "governance_tier": tier,
            "champion_experiment_id": report["champion_experiment_id"],
            "next_receivers": receivers,
            "completed_experiments": len(comparison),
            "capabilities": [
                "state_driven_role_dispatch",
                "tiered_config_only_fast_track",
                "local_sandbox_cycle",
                "wall_time_and_token_telemetry",
                "Codex_session_resume",
                "PR_and_CI_gate_monitoring",
                "hashed_manual_artifact_handoff",
                "cycle_status_and_experiment_comparison",
            ],
            "test_access": False,
        },
    )
    return report
