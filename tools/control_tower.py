#!/usr/bin/env python3
"""BOB-Agent Control Tower: interactive workbench server & standalone offline HTML exporter.

Pure Python standard library (zero extra web dependencies). Reads canonical
governance/coordination state and task contract, performs live SHA-256
verification on protected starter/ files, aggregates runtime telemetry, and
provides safe interactive helpers for Human Gate Authorization generation and
bounded local multi-seed sandbox execution.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.env_readiness import collect_env_readiness
from tools.experiment_review import load_experiment_reviews

from tools.orchestrator.artifact_store import artifact_stores_status
from tools.orchestrator.backends import agent_backends_status
from tools.orchestrator.constants import CycleError
from tools.orchestrator.governance import (
    determine_receivers,
    parse_seeds,
    resolve_governance_tier,
    validate_campaign_authorization,
)
from tools.orchestrator.io_utils import (
    _is_within,
    load_json,
    parse_history,
    sha256_file,
    utc_now,
)
from tools.orchestrator.sandbox import run_local_sandbox_cycle
from tools.orchestrator.task_plugin import (
    list_task_adapters,
    load_task_contract,
)
from tools.orchestrator.telemetry import aggregate_telemetry

TEMPLATE_PATH = Path(__file__).resolve().parent / "ui" / "dashboard.html"
MAX_REQUEST_BODY_BYTES = 256 * 1024
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


class PayloadTooLargeError(ValueError):
    """Raised when an HTTP POST body exceeds MAX_REQUEST_BODY_BYTES."""


class ForbiddenOriginError(ValueError):
    """Raised when an HTTP request fails local Host/Origin CSRF checks."""


def _normalize_host(raw_host: str | None) -> str:
    value = (raw_host or "").strip().lower()
    if value.startswith("["):
        end = value.find("]")
        return value[: end + 1] if end != -1 else value
    return value.split(":", 1)[0]


def validate_local_request_headers(
    *,
    method: str,
    host_header: str | None,
    origin_header: str | None,
    referer_header: str | None,
    bound_host: str,
    bound_port: int,
) -> None:
    """Enforce local-only Host and same-origin POST CSRF checks for the Control Tower server."""
    allowed_hosts = set(_LOOPBACK_HOSTS)
    if bound_host and bound_host not in {"0.0.0.0", "::"}:
        allowed_hosts.add(bound_host.lower())

    if host_header:
        req_host = _normalize_host(host_header)
        if req_host not in allowed_hosts:
            raise ForbiddenOriginError(f"forbidden Host header: {host_header!r}")

    if method.upper() != "POST":
        return

    for label, header_value in (("Origin", origin_header), ("Referer", referer_header)):
        if not header_value:
            continue
        parsed = urlparse(header_value)
        hostname = (parsed.hostname or "").lower()
        if parsed.scheme not in {"http", "https"} or hostname not in allowed_hosts:
            raise ForbiddenOriginError(f"cross-origin POST rejected ({label}={header_value!r})")
        if parsed.port is not None and parsed.port != bound_port:
            raise ForbiddenOriginError(
                f"cross-port POST rejected ({label}={header_value!r}, expected port {bound_port})"
            )


def _git_info(repo: Path) -> tuple[str | None, str | None]:
    head_sha = None
    branch = None
    try:
        r1 = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=False,
        )
        if r1.returncode == 0:
            head_sha = r1.stdout.strip()
        r2 = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=False,
        )
        if r2.returncode == 0:
            branch = r2.stdout.strip() or None
    except OSError:
        pass
    return head_sha, branch


def _verify_protected_summary(repo: Path) -> dict[str, Any]:
    registry_path = repo / "governance" / "protected_files.json"
    if not registry_path.is_file():
        return {"total_count": 0, "verified_count": 0, "all_ok": False, "files": []}
    registry = load_json(registry_path)
    entries: list[dict[str, Any]] = []
    verified = 0
    for entry in registry.get("files", []):
        rel = str(entry.get("path", ""))
        expected = str(entry.get("sha256", "")).lower()
        target = repo / rel
        if not target.is_file():
            entries.append({"path": rel, "ok": False, "status": "MISSING", "expected_sha256": expected})
            continue
        actual = sha256_file(target)
        ok = actual == expected and len(expected) == 64
        if ok:
            verified += 1
        entries.append(
            {
                "path": rel,
                "ok": ok,
                "status": "OK" if ok else "HASH_MISMATCH",
                "expected_sha256": expected,
                "actual_sha256": actual,
            }
        )
    return {
        "total_count": len(entries),
        "verified_count": verified,
        "all_ok": len(entries) > 0 and verified == len(entries),
        "files": entries,
    }


def _load_experiments_csv(repo: Path) -> dict[str, dict[str, Any]]:
    csv_path = repo / "reports" / "experiments.csv"
    if not csv_path.is_file():
        return {}
    by_id: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            exp_id = row.get("experiment_id")
            if exp_id:
                by_id[exp_id] = dict(row)
    return by_id


def _load_interventions(repo: Path) -> list[dict[str, Any]]:
    path = repo / "governance" / "manual_interventions.jsonl"
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get("record_type") != "example":
            records.append(item)
    return records


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _platform_capabilities() -> dict[str, Any]:
    ml_models: list[str] = []
    optional_ml: dict[str, Any] = {}
    try:
        from src.models import list_models, optional_plugins_status

        ml_models = list(list_models())
        optional_ml = optional_plugins_status()
    except Exception:
        pass
    return {
        "agent_backends": agent_backends_status(),
        "artifact_stores": artifact_stores_status(),
        "task_adapters": list(list_task_adapters()),
        "ml_models": ml_models,
        "optional_ml_plugins": optional_ml,
    }


def _available_repo_files(repo: Path) -> dict[str, list[str]]:
    def _glob(rel: str) -> list[str]:
        base = repo / rel
        if not base.is_dir():
            return []
        return sorted(
            p.relative_to(repo).as_posix()
            for p in base.glob("*.json")
            if p.is_file()
        )

    return {
        "experiment_specs": _glob("experiments"),
        "approved_configs": _glob("configs/approved"),
        "candidate_configs": _glob("configs/candidates"),
    }


def build_authorization_preview(
    repo: Path, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate and generate copy-ready bounded_campaign_authorization + audit snippets."""
    raw_ids = payload.get("experiment_ids")
    if isinstance(raw_ids, str):
        exp_ids = [tok.strip() for tok in raw_ids.split(",") if tok.strip()]
    elif isinstance(raw_ids, list):
        exp_ids = [str(item).strip() for item in raw_ids if str(item).strip()]
    else:
        raise CycleError("experiment_ids must be a comma-separated string or list")
    if not exp_ids:
        raise CycleError("experiment_ids must not be empty")

    max_completed = int(payload.get("max_completed_experiments", len(exp_ids)))
    max_role_steps = int(payload.get("max_role_steps", max(6, len(exp_ids) * 6)))
    raw_tiers = payload.get("allowed_governance_tiers") or ["standard", "config_only"]
    if isinstance(raw_tiers, str):
        tiers = [tok.strip() for tok in raw_tiers.split(",") if tok.strip()]
    else:
        tiers = [str(item).strip() for item in raw_tiers]

    authorization_block = {
        "status": "ALLOWED",
        "experiment_ids": exp_ids,
        "max_completed_experiments": max_completed,
        "max_role_steps": max_role_steps,
        "data_mode": "train_valid_only",
        "automatic_public_valid": True,
        "allowed_governance_tiers": tiers,
        "test_access": False,
        "final_approval_allowed": False,
    }
    validated = validate_campaign_authorization(
        {"bounded_campaign_authorization": authorization_block},
        start_experiment_id=exp_ids[0],
        requested_iterations=max_completed,
        requested_role_steps=max_role_steps,
    )
    head_sha, _ = _git_info(repo)
    requested_by = str(payload.get("requested_by") or "human-repository-owner").strip()
    reason = str(
        payload.get("reason")
        or f"Authorize bounded train_valid_only campaign for {', '.join(exp_ids)}"
    ).strip()

    intervention_record = {
        "record_type": "manual_intervention",
        "timestamp_utc": utc_now(),
        "requested_by": requested_by,
        "recorded_by_role": "A",
        "scope": (
            f"bounded_campaign_authorization for {', '.join(exp_ids)} "
            f"(tiers={tiers}, max_role_steps={max_role_steps}, train_valid_only)"
        ),
        "reason": reason,
        "decision": "approve_bounded_campaign",
        "status": "authorized_pending_pr_merge",
        "approved_against_commit_sha": head_sha or ("0" * 40),
        "authorization_hash": validated.authorization_hash,
        "test_access": False,
        "final_approval_allowed": False,
    }
    return {
        "valid": True,
        "authorization_hash": validated.authorization_hash,
        "bounded_campaign_authorization": authorization_block,
        "manual_intervention_jsonl": json.dumps(intervention_record, ensure_ascii=False),
        "test_access": False,
    }


def run_sandbox_from_payload(
    repo: Path, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Safely launch a bounded local synthetic sandbox cycle from a UI JSON payload."""
    repo = repo.resolve()

    def _safe_repo_file(field: str) -> Path:
        raw = str(payload.get(field, "")).strip()
        if not raw:
            raise CycleError(f"sandbox payload requires {field}")
        candidate = (repo / raw).resolve()
        if not _is_within(candidate, repo) or not candidate.is_file():
            raise CycleError(f"{field} must be an existing file inside the repository: {raw}")
        return candidate

    spec_path = _safe_repo_file("experiment_spec")
    baseline_path = _safe_repo_file("baseline_config")
    candidate_path = _safe_repo_file("candidate_config")

    raw_data_dir = str(payload.get("data_dir", "")).strip()
    if not raw_data_dir:
        raise CycleError("sandbox payload requires data_dir")
    data_dir = Path(raw_data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise CycleError(f"data_dir does not exist: {data_dir}")

    seeds = parse_seeds(payload.get("seeds"), fallback_seed=int(payload.get("seed", 0)))
    max_batches = int(payload.get("max_batches", 1))
    if max_batches < 1 or max_batches > 50:
        raise CycleError("UI sandbox max_batches must be between 1 and 50")

    return run_local_sandbox_cycle(
        repo,
        experiment_spec_path=spec_path,
        baseline_config_path=baseline_path,
        candidate_config_path=candidate_path,
        data_dir=data_dir,
        runtime_root=repo / "artifacts" / "agent_cycle",
        seeds=seeds,
        max_batches=max_batches,
        allow_real_valid=False,  # Web UI always stays bounded synthetic-only
    )


def run_quant_backtest_from_payload(
    repo: Path, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Run an interactive, anti-leakage BOB-Quant Canary + Walk-Forward backtest from UI JSON."""
    from src.quant.canary import run_lookahead_canary_audit
    from src.quant.data import (
        generate_synthetic_market_panel,
        load_market_panel,
        walk_forward_fold_slices,
    )
    from src.quant.evaluator import VALID_WEIGHTING_MODES, evaluate_walk_forward
    from src.quant.factors import REGISTERED_FACTORS, build_strategy_signal
    from src.quant.integrity import verify_quant_protected_files

    repo = repo.resolve()
    integrity = verify_quant_protected_files(repo)
    if not integrity["all_ok"]:
        raise CycleError(f"protected quant evaluator/canary check failed: {integrity}")

    contract = load_json(repo / "governance" / "quant_task_contract.json")
    if contract.get("test_access_allowed") is not False:
        raise CycleError("quant_task_contract must enforce test_access_allowed=false")

    kind = str(payload.get("kind", "single_factor")).strip()
    ema_span = int(payload.get("ema_span", 10))
    if not 1 <= ema_span <= 30:
        raise CycleError("ema_span must be between 1 and 30")
    rebalance_buffer = float(payload.get("rebalance_buffer", 0.30))
    if not 0.0 <= rebalance_buffer <= 0.8:
        raise CycleError("rebalance_buffer must be between 0.0 and 0.8")
    cost_bps = float(payload.get("transaction_cost_bps", contract.get("transaction_cost_bps", 10.0)))
    if not 0.0 <= cost_bps <= 50.0:
        raise CycleError("transaction_cost_bps must be between 0 and 50")
    weighting_mode = str(payload.get("weighting_mode", "inv_vol")).strip()
    if weighting_mode not in VALID_WEIGHTING_MODES:
        raise CycleError(f"weighting_mode must be one of {VALID_WEIGHTING_MODES}")

    strategy: dict[str, Any] = {
        "kind": kind,
        "ema_span": ema_span,
        "rebalance_buffer": rebalance_buffer,
        "weighting_mode": weighting_mode,
    }
    if kind == "single_factor":
        factor = str(payload.get("factor", "mom_252d_skip21")).strip()
        if factor not in REGISTERED_FACTORS:
            raise CycleError(f"unknown factor {factor!r}")
        strategy["factor"] = factor
    elif kind == "walk_forward_ridge":
        raw_factors = payload.get("factors") or [
            "crash_protected_mom_12m",
            "mom_252d_skip21",
            "vol_scaled_mom_120d",
            "vol_price_confirm_20d",
        ]
        if isinstance(raw_factors, str):
            factors = [f.strip() for f in raw_factors.split(",") if f.strip()]
        else:
            factors = [str(f).strip() for f in raw_factors if str(f).strip()]
        if len(factors) < 2 or any(f not in REGISTERED_FACTORS for f in factors):
            raise CycleError("walk_forward_ridge requires at least 2 registered factors")
        strategy["factors"] = factors
        strategy["ridge_alpha"] = float(payload.get("ridge_alpha", 50.0))
        strategy["horizon"] = int(payload.get("horizon", 10))
    else:
        raise CycleError(f"unsupported quant backtest kind: {kind!r}")

    data_mode = str(payload.get("data_mode", "auto")).strip().lower()
    real_dir = repo / "data" / "quant"
    use_real = data_mode == "real" or (data_mode == "auto" and real_dir.is_dir() and any(real_dir.glob("*.csv")))
    if use_real:
        panel = load_market_panel(
            real_dir,
            symbols=contract.get("universe"),
            max_date=str(contract["maximum_development_date"]),
            allow_test=False,
        )
        valid_start, valid_end = contract["splits"]["valid"]
        data_source = f"public_etf_ohlcv({panel.n_assets} ETFs)"
    else:
        panel = generate_synthetic_market_panel(n_days=1260, n_assets=16, seed=42)
        valid_start = panel.dates[int(panel.n_days * 0.70)]
        valid_end = panel.dates[-1]
        data_source = "synthetic_market(seed=42)"

    folds = walk_forward_fold_slices(
        panel.dates,
        valid_start=str(valid_start),
        valid_end=str(valid_end),
        n_folds=int(contract.get("walk_forward_folds", 3)),
    )
    probe_train_end = int(folds[0]["train_end_idx"])
    probe_indices = (
        [probe_train_end, int(folds[0]["eval_end_idx"]), int(folds[1]["eval_end_idx"])]
        if kind == "walk_forward_ridge"
        else [max(65, int(probe_train_end * 0.60)), probe_train_end, int(folds[1]["eval_start_idx"])]
    )
    canary = run_lookahead_canary_audit(
        panel,
        lambda p: build_strategy_signal(p, strategy, train_end_idx=probe_train_end)[0],
        probe_indices=probe_indices,
    )
    if not canary["passed"]:
        return {
            "status": "REJECT_LOOKAHEAD",
            "data_source": data_source,
            "strategy": strategy,
            "canary_audit": canary,
            "metrics": None,
            "equity_curve": [],
            "test_access": False,
        }

    wf = evaluate_walk_forward(
        panel,
        strategy,
        folds,
        transaction_cost_bps=cost_bps,
        top_quantile=float(contract.get("top_quantile", 0.25)),
        market_neutral=bool(contract.get("market_neutral", True)),
        n_trials=1,
    )
    return {
        "status": "CAUSALITY_VERIFIED_BACKTEST_COMPLETE",
        "data_source": data_source,
        "strategy": strategy,
        "canary_audit": canary,
        "metrics": {
            "net_sharpe": wf["net_sharpe"],
            "deflated_sharpe_ratio": wf["deflated_sharpe_ratio"],
            "rank_ic": wf["rank_ic"],
            "icir": wf["icir"],
            "annual_return": wf["annual_return"],
            "max_drawdown": wf["max_drawdown"],
            "market_beta": wf["market_beta"],
            "daily_turnover": wf["daily_turnover"],
            "weighting_mode": wf["weighting_mode"],
            "transaction_cost_bps": cost_bps,
        },
        "per_fold": wf["per_fold"],
        "equity_curve": wf["equity_curve"],
        "test_access": False,
    }


def _load_feedback_study(repo: Path) -> dict[str, Any] | None:
    """Show only the latest published run, with its input protocol and source path."""
    directory = repo / "artifacts" / "agent_value"
    path = max(directory.glob("*/report.json"), default=None)
    if path is None or not _is_within(path.resolve(), repo.resolve()):
        return None
    try:
        from src.quant.benchmark_protocol import protocol_hash
        from tools.agent_value_benchmark import ARMS, FEEDBACK, mean_available, paired_deltas, summarize_arms

        report = load_json(path)
        spec = report["protocol"]
        if (report["study"] != "agent_marginal_value_4arm_benchmark"
                or report["test_access"] is not False or spec["test_access"] is not False
                or report["protocol_sha256"] != protocol_hash(spec)
                or report["data_hash"] != spec["data_hash"]
                or report["arm_summary"] != summarize_arms(report["per_round"])):
            raise ValueError("Inconsistent benchmark evidence")
        groups = []
        for window in report["windows"]:
            rows = [r for r in report["per_round"] if r["window_id"] == window["id"]]
            seeds = [(i + 1, spec["first_seed"] + i) for i in range(spec["rounds"])]
            if [(r["round"], r["seed"]) for r in rows] != seeds or summarize_arms(rows) != window["arm_summary"]:
                raise ValueError("Incomplete window")
            pairs = [paired_deltas(r)[FEEDBACK] for r in rows]
            if (mean_available(pairs) != window["paired_contrasts"][FEEDBACK]
                    or sum(p is not None for p in pairs) != window["matched_feedback_pairs"]):
                raise ValueError("Unverified feedback comparison")
            groups.append({
                "id": window["id"], "arms": window["arm_summary"],
                "pairs": window["matched_feedback_pairs"], "delta": window["paired_contrasts"][FEEDBACK],
            })
        if [g["id"] for g in groups] != [w["id"] for w in spec["windows"]]:
            raise ValueError("Inconsistent dates")
        if (mean_available([g["delta"] for g in groups]) != report["causal_contrasts"][FEEDBACK]
                or sum(g["pairs"] for g in groups) != report["matched_feedback_pairs"]):
            raise ValueError("Inconsistent feedback totals")
        return {
            "source": path.relative_to(repo).as_posix(), "commit_sha": report["commit_sha"],
            "protocol_sha256": report["protocol_sha256"], "data_mode": spec["data_mode"],
            "backend": spec["backend"], "budget": spec["budget"], "arms": list(ARMS),
            "groups": [{"id": "全部窗口", "arms": report["arm_summary"],
                        "pairs": report["matched_feedback_pairs"], "delta": report["causal_contrasts"][FEEDBACK]},
                       *groups],
        }
    except (ImportError, CycleError, KeyError, TypeError, ValueError, AttributeError):
        return {"error": "最新四组对照报告的协议或统计记录无法核验。", "source": str(path.relative_to(repo))}


def _load_quant_overview(repo: Path) -> dict[str, Any]:
    """Load BOB-Quant task contract, protected hashes, and latest campaign summary."""
    contract_path = repo / "governance" / "quant_task_contract.json"
    summary_path = repo / "reports" / "quant_campaign_summary.json"
    available_factors: list[str] = []
    protected_quant: dict[str, Any] = {"all_ok": False, "verified_count": 0, "total_count": 0, "files": []}
    try:
        from src.quant.factors import REGISTERED_FACTORS
        from src.quant.integrity import verify_quant_protected_files

        available_factors = sorted(REGISTERED_FACTORS)
        protected_quant = verify_quant_protected_files(repo)
    except Exception:
        pass
    out: dict[str, Any] = {
        "available": False,
        "contract": None,
        "summary": None,
        "protected_files": protected_quant,
        "available_factors": available_factors,
        "test_access": False,
    }
    comparison = repo / "reports" / "quant_evaluator_comparison.md"
    if comparison.is_file() and comparison.resolve().is_relative_to(repo.resolve()):
        out["evaluator_comparison"] = comparison.read_text(encoding="utf-8")
    if contract_path.is_file():
        try:
            out["contract"] = load_json(contract_path)
        except Exception:
            out["contract"] = None
    if summary_path.is_file():
        try:
            out["summary"] = load_json(summary_path)
            out["available"] = True
        except Exception:
            out["summary"] = None
    return out


def collect_overview(repo: Path, *, live_server: bool = False) -> dict[str, Any]:
    """Assemble the full read-only Control Tower JSON snapshot."""
    repo = repo.resolve()
    current_state = load_json(repo / "coordination" / "current_state.json")
    current_experiment = load_json(repo / "coordination" / "current_experiment.json")
    policy = load_json(repo / "governance" / "policy.json")
    history = parse_history(repo / "coordination" / "experiment_history.jsonl")
    csv_rows = _load_experiments_csv(repo)
    telemetry = aggregate_telemetry(repo / "artifacts" / "agent_cycle")
    protected = _verify_protected_summary(repo)
    interventions = _load_interventions(repo)
    head_sha, branch = _git_info(repo)

    task_contract_summary: dict[str, Any] | None = None
    try:
        contract = load_task_contract(repo)
        task_contract_summary = {
            "task_id": contract.task_id,
            "adapter": contract.adapter,
            "display_name": contract.display_name,
            "ranking_scope": contract.ranking_scope,
            "label_column": contract.label_column,
            "primary_definition": contract.primary_definition,
            "maximum_development_date": contract.maximum_development_date,
            "test_access_allowed": contract.test_access_allowed,
        }
    except CycleError:
        task_contract_summary = None

    active_id = str(
        current_experiment.get("experiment_id")
        or current_state.get("active_experiment_id")
        or ""
    )
    tier = resolve_governance_tier(active_id, current_experiment, current_state, repo=repo)
    receivers = determine_receivers(active_id, current_experiment, current_state)

    experiments: list[dict[str, Any]] = []
    for record in history:
        if record.get("record_type") != "experiment_decision":
            continue
        exp_id = str(record.get("experiment_id", ""))
        csv_row = csv_rows.get(exp_id, {})
        tel_row = telemetry["by_experiment"].get(exp_id, {})
        wall_val = _float_or_none(csv_row.get("wall_time")) or 0.0
        tok_val = int(float(csv_row.get("tokens") or 0))
        if tel_row:
            wall_val = max(wall_val, float(tel_row.get("wall_time_seconds", 0.0)))
            tok_val = max(tok_val, int(tel_row.get("total_tokens", 0)))
        experiments.append(
            {
                "experiment_id": exp_id,
                "decision": record.get("decision"),
                "hypothesis": csv_row.get("hypothesis") or record.get("hypothesis") or "",
                "code_change": csv_row.get("code_change") or record.get("single_scientific_change") or "",
                "baseline_primary": _float_or_none(record.get("baseline_primary")),
                "candidate_primary": _float_or_none(record.get("candidate_primary")),
                "primary_delta": _float_or_none(record.get("primary_delta")),
                "gauc": _float_or_none(csv_row.get("gauc")),
                "ndcg5": _float_or_none(csv_row.get("ndcg5")),
                "wall_time": wall_val,
                "tokens": tok_val,
                "test_access": bool(record.get("test_access", False)),
            }
        )

    champion_id = current_experiment.get(
        "retained_champion_experiment_id",
        current_state.get("cycle_decision", {}).get("retained_champion_experiment_id")
        or active_id,
    )
    champion_primary = _float_or_none(
        current_experiment.get("retained_champion_primary")
        or policy.get("improvement_rule", {}).get("baseline_primary")
    )

    try:
        readiness = collect_env_readiness(repo)
    except Exception as exc:
        readiness = {"error": str(exc), "test_access": False}

    return {
        "schema_version": 2,
        "meta": {
            "repo_name": repo.name,
            "head_sha": head_sha,
            "branch": branch,
            "generated_at_utc": utc_now(),
            "live_server": live_server,
            "test_access": False,
        },
        "task_contract": task_contract_summary,
        "platform": _platform_capabilities(),
        "readiness": readiness,
        "available_files": _available_repo_files(repo),
        "state": {
            "active_experiment_id": active_id,
            "state": current_state.get("state") or current_experiment.get("status"),
            "governance_tier": tier,
            "next_receiver": current_state.get("next_receiver"),
            "next_receivers": receivers,
            "champion_experiment_id": champion_id,
            "champion_primary": champion_primary,
            "epsilon": float(policy.get("epsilon", 0.002)),
            "consecutive_no_improve": int(current_state.get("consecutive_no_improve", 0)),
            "consecutive_no_improve_limit": int(policy.get("consecutive_no_improve", 3)),
            "stage_gates": current_state.get("stage_gates", {}),
            "role_statuses": current_state.get("role_statuses", {}),
            "state_archives": current_state.get("state_archives", {}),
        },
        "protected_files": protected,
        "experiments": experiments,
        "reviews": load_experiment_reviews(repo, history),
        "feedback_study": _load_feedback_study(repo),
        "quant": _load_quant_overview(repo),
        "interventions": interventions,
        "telemetry": telemetry,
    }


def render_dashboard_html(
    overview: Mapping[str, Any], template_path: Path = TEMPLATE_PATH
) -> str:
    template = template_path.read_text(encoding="utf-8")
    safe_json = json.dumps(overview, ensure_ascii=False).replace("</", "<\\/")
    return template.replace("__CONTROL_TOWER_DATA__", safe_json)


def export_static_dashboard(repo: Path, output_path: Path) -> Path:
    overview = collect_overview(repo, live_server=False)
    html = render_dashboard_html(overview)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def create_control_tower_server(
    repo: Path, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    repo = repo.resolve()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _check_headers(self, method: str) -> None:
            actual_port = int(self.server.server_address[1])
            validate_local_request_headers(
                method=method,
                host_header=self.headers.get("Host"),
                origin_header=self.headers.get("Origin"),
                referer_header=self.headers.get("Referer"),
                bound_host=host,
                bound_port=actual_port,
            )

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0").strip()
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise CycleError(f"invalid Content-Length: {raw_len!r}") from exc
            if length < 0:
                raise CycleError("Content-Length must be non-negative")
            if length > MAX_REQUEST_BODY_BYTES:
                raise PayloadTooLargeError(
                    f"request body {length} bytes exceeds limit {MAX_REQUEST_BODY_BYTES} bytes"
                )
            raw = self.rfile.read(length).decode("utf-8")
            value = json.loads(raw or "{}")
            if not isinstance(value, dict):
                raise CycleError("request body must be a JSON object")
            return value

        def do_GET(self) -> None:  # noqa: N802
            try:
                self._check_headers("GET")
                if self.path in ("/", "/index.html", "/demo"):
                    if self.path == "/demo":
                        from tools.research_demo import render_demo

                        try:
                            body = render_demo(repo).encode("utf-8")
                        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, ArithmeticError):
                            self._send_json(409, {"error": "Research evidence unavailable or inconsistent"})
                            return
                    else:
                        overview = collect_overview(repo, live_server=True)
                        body = render_dashboard_html(overview).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/api/overview":
                    self._send_json(200, collect_overview(repo, live_server=True))
                    return
                if self.path == "/api/readiness":
                    self._send_json(200, collect_env_readiness(repo))
                    return
                if self.path == "/api/quant":
                    self._send_json(200, _load_quant_overview(repo))
                    return
                self.send_response(404)
                self.end_headers()
            except ForbiddenOriginError as exc:
                self._send_json(403, {"error": str(exc), "test_access": False})

        def do_POST(self) -> None:  # noqa: N802
            try:
                self._check_headers("POST")
                payload = self._read_json_body()
                if self.path == "/api/authorization-preview":
                    self._send_json(200, build_authorization_preview(repo, payload))
                    return
                if self.path == "/api/sandbox-run":
                    self._send_json(200, run_sandbox_from_payload(repo, payload))
                    return
                if self.path == "/api/quant-backtest":
                    self._send_json(200, run_quant_backtest_from_payload(repo, payload))
                    return
                self._send_json(404, {"error": f"unknown endpoint: {self.path}"})
            except ForbiddenOriginError as exc:
                self._send_json(403, {"error": str(exc), "test_access": False})
            except PayloadTooLargeError as exc:
                self._send_json(413, {"error": str(exc), "test_access": False})
            except (CycleError, ValueError, OSError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc), "test_access": False})

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return _ReusableThreadingHTTPServer((host, port), Handler)


def serve_control_tower(repo: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    server: ThreadingHTTPServer | None = None
    bound_port = port
    for candidate in range(port, port + 20):
        try:
            server = create_control_tower_server(repo, host=host, port=candidate)
            bound_port = int(server.server_address[1])
            break
        except OSError:
            if port == 0:
                raise
            continue
    if server is None:
        raise OSError(f"Unable to bind Control Tower on {host}:{port}-{port + 19}")
    if bound_port != port:
        print(f"Port {port} is already in use; switched automatically to port {bound_port}.")
    print(f"BOB-Agent Control Tower running at http://{host}:{bound_port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--serve", action="store_true", help="start local HTTP workbench server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export", type=Path, help="export standalone offline HTML snapshot")
    parser.add_argument("--json", action="store_true", help="print live overview JSON to stdout")
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    if args.export:
        written = export_static_dashboard(repo, args.export.resolve())
        print(f"EXPORTED_CONTROL_TOWER={written}")
        return 0
    if args.json:
        print(json.dumps(collect_overview(repo, live_server=False), indent=2, ensure_ascii=False))
        return 0
    if args.serve:
        serve_control_tower(repo, host=args.host, port=args.port)
        return 0

    default_out = repo / "artifacts" / "control_tower.html"
    written = export_static_dashboard(repo, default_out)
    print(f"EXPORTED_CONTROL_TOWER={written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
