#!/usr/bin/env python3
"""BOB-Agent Control Tower: live dashboard server & standalone static HTML exporter.

Pure Python standard library (zero extra web dependencies). Reads canonical
governance/coordination state, performs live SHA-256 verification on protected
starter/ files, aggregates runtime telemetry, and serves either a live local
HTTP server or a self-contained offline HTML report.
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

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.orchestrator.governance import (
    determine_receivers,
    resolve_governance_tier,
)
from tools.orchestrator.io_utils import (
    load_json,
    parse_history,
    sha256_file,
    utc_now,
)
from tools.orchestrator.telemetry import aggregate_telemetry

TEMPLATE_PATH = Path(__file__).resolve().parent / "ui" / "dashboard.html"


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

    active_id = str(
        current_experiment.get("experiment_id")
        or current_state.get("active_experiment_id")
        or ""
    )
    tier = resolve_governance_tier(active_id, current_experiment, current_state, repo=repo)
    receivers = determine_receivers(active_id, current_experiment, current_state)

    experiments: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for record in history:
        if record.get("record_type") != "experiment_decision":
            continue
        exp_id = str(record.get("experiment_id", ""))
        seen_ids.add(exp_id)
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

    return {
        "schema_version": 1,
        "meta": {
            "repo_name": repo.name,
            "head_sha": head_sha,
            "branch": branch,
            "generated_at_utc": utc_now(),
            "live_server": live_server,
            "test_access": False,
        },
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


def serve_control_tower(repo: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                overview = collect_overview(repo, live_server=True)
                body = render_dashboard_html(overview).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/overview":
                overview = collect_overview(repo, live_server=True)
                body = json.dumps(overview, ensure_ascii=False, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"BOB-Agent Control Tower running at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--serve", action="store_true", help="start local HTTP dashboard server")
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
