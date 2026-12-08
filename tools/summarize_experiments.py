#!/usr/bin/env python3
"""Sync reports/experiments.csv from history + telemetry and render a Markdown summary."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.orchestrator.io_utils import parse_history
from tools.orchestrator.telemetry import aggregate_telemetry


REQUIRED_COLUMNS = [
    "experiment_id",
    "hypothesis",
    "code_change",
    "gauc",
    "ndcg5",
    "primary_score",
    "error",
    "recovery",
    "manual_intervention",
    "tokens",
    "wall_time",
    "gpu_usage",
]


def _load_existing_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        return []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != REQUIRED_COLUMNS:
            raise ValueError("experiments.csv header does not match the contract")
        return [dict(row) for row in reader]


def _evaluation_metrics_index(repo: Path) -> dict[str, dict[str, float]]:
    """Index candidate GAUC / nDCG@5 / primary metrics from committed evaluation reports."""
    metrics_by_exp: dict[str, dict[str, float]] = {}
    eval_dir = repo / "reports" / "evaluation"
    if not eval_dir.is_dir():
        return metrics_by_exp
    for path in sorted(eval_dir.glob("*candidate_metrics.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        exp_id = doc.get("experiment_id")
        metrics = doc.get("metrics")
        if isinstance(exp_id, str) and isinstance(metrics, dict):
            gauc = metrics.get("GAUC")
            ndcg5 = metrics.get("nDCG@5")
            primary = metrics.get("primary")
            if gauc is not None and ndcg5 is not None and primary is not None:
                metrics_by_exp[exp_id] = {
                    "gauc": float(gauc),
                    "ndcg5": float(ndcg5),
                    "primary": float(primary),
                }
    return metrics_by_exp


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value)) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def sync_experiments_csv(repo: Path, csv_path: Path) -> list[dict[str, str]]:
    """Sync canonical experiment_history decisions and runtime telemetry into experiments.csv."""
    repo = repo.resolve()
    existing_rows = _load_existing_rows(csv_path)
    by_id: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for row in existing_rows:
        exp_id = row.get("experiment_id", "")
        if exp_id:
            by_id[exp_id] = row
            order.append(exp_id)

    history = parse_history(repo / "coordination" / "experiment_history.jsonl")
    eval_metrics = _evaluation_metrics_index(repo)
    telemetry = aggregate_telemetry(repo / "artifacts" / "agent_cycle")
    tel_by_exp = telemetry.get("by_experiment", {})

    for record in history:
        if record.get("record_type") != "experiment_decision":
            continue
        exp_id = str(record.get("experiment_id", "")).strip()
        if not exp_id:
            continue
        row = by_id.get(exp_id)
        if row is None:
            row = {col: "" for col in REQUIRED_COLUMNS}
            row["experiment_id"] = exp_id
            row["manual_intervention"] = "0"
            row["tokens"] = "0"
            row["wall_time"] = "0.0"
            row["gpu_usage"] = "0.0"
            by_id[exp_id] = row
            order.append(exp_id)

        if not row.get("hypothesis"):
            row["hypothesis"] = str(record.get("hypothesis") or "")
        if not row.get("code_change"):
            row["code_change"] = str(record.get("single_scientific_change") or "")

        eval_row = eval_metrics.get(exp_id, {})
        if not row.get("gauc") and "gauc" in eval_row:
            row["gauc"] = str(eval_row["gauc"])
        if not row.get("ndcg5") and "ndcg5" in eval_row:
            row["ndcg5"] = str(eval_row["ndcg5"])
        cand_primary = record.get("candidate_primary")
        if not row.get("primary_score") and cand_primary is not None:
            row["primary_score"] = str(cand_primary)
        if not row.get("recovery"):
            base = record.get("baseline_primary")
            delta = record.get("primary_delta")
            decision = record.get("decision")
            row["recovery"] = (
                f"baseline_primary={base}; delta={delta}; "
                f"decision={decision}; test_access=false"
            )

    for exp_id in order:
        row = by_id[exp_id]
        tel = tel_by_exp.get(exp_id)
        if tel:
            best_tokens = max(_as_int(row.get("tokens")), int(tel.get("total_tokens", 0)))
            best_wall = max(
                _as_float(row.get("wall_time")),
                float(tel.get("wall_time_seconds", 0.0)),
            )
            row["tokens"] = str(best_tokens)
            row["wall_time"] = str(round(best_wall, 4))

    synced_rows = [by_id[exp_id] for exp_id in order]
    if not csv_path.is_file() or synced_rows != existing_rows:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for row in synced_rows:
                writer.writerow({col: row.get(col, "") for col in REQUIRED_COLUMNS})
    return synced_rows


def render_summary_markdown(rows: list[dict[str, str]]) -> str:
    valid_rows = []
    for row in rows:
        try:
            primary = float(row["primary_score"])
        except (TypeError, ValueError):
            continue
        valid_rows.append((primary, row))
    valid_rows.sort(key=lambda item: item[0], reverse=True)

    lines = [
        "# Experiment results",
        "",
        f"Recorded experiments: **{len(rows)}**",
        f"Experiments with numeric primary score: **{len(valid_rows)}**",
        "",
        "| Rank | Experiment | Hypothesis | GAUC | nDCG@5 | Primary | Wall (s) | Tokens |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, (_, row) in enumerate(valid_rows, start=1):
        hypothesis = row["hypothesis"].replace("|", "\\|")
        lines.append(
            f"| {rank} | {row['experiment_id']} | {hypothesis} | "
            f"{row['gauc']} | {row['ndcg5']} | {row['primary_score']} | "
            f"{row.get('wall_time', '0.0')} | {row.get('tokens', '0')} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--input", type=Path, default=Path("reports/experiments.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/results_summary.md"))
    parser.add_argument(
        "--sync",
        action="store_true",
        help="sync experiment_history.jsonl and runtime telemetry into experiments.csv before summarizing",
    )
    args = parser.parse_args(argv)

    try:
        if args.sync:
            rows = sync_experiments_csv(args.repo, args.input)
        else:
            rows = _load_existing_rows(args.input)
    except ValueError as exc:
        print(f"SUMMARY FAILED: {exc}")
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_summary_markdown(rows), encoding="utf-8")
    print(f"WROTE: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
