"""Wall-time and token telemetry extraction, JSONL recording, and aggregation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from tools.orchestrator.io_utils import utc_now, write_json


def extract_token_usage(events_text: str) -> dict[str, int]:
    """Parse Codex CLI JSONL event logs to sum input, cached, output, and total tokens."""
    input_tokens = 0
    cached_input_tokens = 0
    output_tokens = 0
    explicit_total = 0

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
        usage = event.get("usage")
        if not isinstance(usage, dict):
            # Also check nested turn/response usage objects
            for nested_key in ("turn", "response", "result"):
                nested = event.get(nested_key)
                if isinstance(nested, dict) and isinstance(nested.get("usage"), dict):
                    usage = nested["usage"]
                    break
        if not isinstance(usage, dict):
            continue
        inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        cached = int(usage.get("cached_input_tokens") or 0)
        out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        tot = int(usage.get("total_tokens") or 0)
        input_tokens += max(0, inp)
        cached_input_tokens += max(0, cached)
        output_tokens += max(0, out)
        explicit_total += max(0, tot)

    total_tokens = explicit_total if explicit_total > 0 else (input_tokens + output_tokens)
    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def record_step_telemetry(
    runtime: Path,
    *,
    experiment_id: str,
    role: str,
    status: str,
    wall_time_seconds: float,
    token_usage: Mapping[str, int] | None = None,
    governance_tier: str = "standard",
    mode: str = "codex",
) -> dict[str, Any]:
    """Append one telemetry event to runtime/telemetry.jsonl and refresh summary."""
    runtime.mkdir(parents=True, exist_ok=True)
    tokens = dict(token_usage or {})
    record = {
        "schema_version": 1,
        "recorded_at_utc": utc_now(),
        "experiment_id": experiment_id,
        "role": role,
        "status": status,
        "governance_tier": governance_tier,
        "mode": mode,
        "wall_time_seconds": round(max(0.0, float(wall_time_seconds)), 4),
        "input_tokens": int(tokens.get("input_tokens", 0)),
        "cached_input_tokens": int(tokens.get("cached_input_tokens", 0)),
        "output_tokens": int(tokens.get("output_tokens", 0)),
        "total_tokens": int(tokens.get("total_tokens", 0)),
        "test_access": False,
    }
    log_path = runtime / "telemetry.jsonl"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    summary = summarize_telemetry_log(log_path)
    write_json(runtime / "telemetry_summary.json", summary)
    return record


def summarize_telemetry_log(log_path: Path) -> dict[str, Any]:
    """Compute per-experiment and per-role totals from one telemetry.jsonl log."""
    total_wall = 0.0
    total_tokens = 0
    total_input = 0
    total_output = 0
    steps = 0
    by_role: dict[str, dict[str, Any]] = {}
    by_experiment: dict[str, dict[str, Any]] = {}

    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(item, dict):
                continue
            steps += 1
            wall = float(item.get("wall_time_seconds", 0.0))
            toks = int(item.get("total_tokens", 0))
            inp = int(item.get("input_tokens", 0))
            out = int(item.get("output_tokens", 0))
            total_wall += wall
            total_tokens += toks
            total_input += inp
            total_output += out

            role = str(item.get("role", "UNKNOWN"))
            role_bucket = by_role.setdefault(
                role, {"steps": 0, "wall_time_seconds": 0.0, "total_tokens": 0}
            )
            role_bucket["steps"] += 1
            role_bucket["wall_time_seconds"] = round(
                role_bucket["wall_time_seconds"] + wall, 4
            )
            role_bucket["total_tokens"] += toks

            exp = str(item.get("experiment_id", "UNKNOWN"))
            exp_bucket = by_experiment.setdefault(
                exp, {"steps": 0, "wall_time_seconds": 0.0, "total_tokens": 0}
            )
            exp_bucket["steps"] += 1
            exp_bucket["wall_time_seconds"] = round(
                exp_bucket["wall_time_seconds"] + wall, 4
            )
            exp_bucket["total_tokens"] += toks

    return {
        "schema_version": 1,
        "updated_at_utc": utc_now(),
        "total_steps": steps,
        "total_wall_time_seconds": round(total_wall, 4),
        "total_tokens": total_tokens,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "by_role": by_role,
        "by_experiment": by_experiment,
        "test_access": False,
    }


def aggregate_telemetry(artifacts_root: Path) -> dict[str, Any]:
    """Aggregate telemetry across all runtime subdirectories under artifacts/agent_cycle."""
    total_steps = 0
    total_wall = 0.0
    total_tokens = 0
    by_experiment: dict[str, dict[str, Any]] = {}
    by_role: dict[str, dict[str, Any]] = {}
    sandbox_decisions: list[dict[str, Any]] = []

    if artifacts_root.is_dir():
        for log_path in sorted(artifacts_root.rglob("telemetry.jsonl")):
            part = summarize_telemetry_log(log_path)
            total_steps += part["total_steps"]
            total_wall += part["total_wall_time_seconds"]
            total_tokens += part["total_tokens"]
            for exp_id, stats in part["by_experiment"].items():
                dest = by_experiment.setdefault(
                    exp_id, {"steps": 0, "wall_time_seconds": 0.0, "total_tokens": 0}
                )
                dest["steps"] += stats["steps"]
                dest["wall_time_seconds"] = round(
                    dest["wall_time_seconds"] + stats["wall_time_seconds"], 4
                )
                dest["total_tokens"] += stats["total_tokens"]
            for role, stats in part["by_role"].items():
                dest = by_role.setdefault(
                    role, {"steps": 0, "wall_time_seconds": 0.0, "total_tokens": 0}
                )
                dest["steps"] += stats["steps"]
                dest["wall_time_seconds"] = round(
                    dest["wall_time_seconds"] + stats["wall_time_seconds"], 4
                )
                dest["total_tokens"] += stats["total_tokens"]

        for dec_path in sorted(artifacts_root.rglob("sandbox_decision.json")):
            try:
                payload = json.loads(dec_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    sandbox_decisions.append(payload)
            except (OSError, json.JSONDecodeError):
                continue

    return {
        "total_steps": total_steps,
        "total_wall_time_seconds": round(total_wall, 4),
        "total_tokens": total_tokens,
        "by_experiment": by_experiment,
        "by_role": by_role,
        "sandbox_decisions": sandbox_decisions,
    }
