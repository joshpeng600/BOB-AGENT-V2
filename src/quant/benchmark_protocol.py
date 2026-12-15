"""Versioned, validation-only windows and resource limits for the feedback study."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from src.quant.data import MarketPanel, walk_forward_fold_slices


def protocol_hash(protocol: dict[str, Any]) -> str:
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _integer(value: Any, field: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")


def _period(value: Any) -> tuple[str, str]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("Each period requires two ISO dates")
    for text in value:
        if not isinstance(text, str) or date.fromisoformat(text).isoformat() != text:
            raise ValueError("Expected a YYYY-MM-DD date")
    return value[0], value[1]


def load_protocol(
    path: Path, contract: dict[str, Any], *, plan_size: int,
    budget: int | None = None, rounds: int | None = None,
) -> dict[str, Any]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("schema_version") != 2 or not spec.get("protocol_id"):
        raise ValueError("Expected a version 2 benchmark protocol")
    if spec.get("test_access") is not False or contract.get("test_access_allowed") is not False:
        raise ValueError("Benchmark requires test_access=false")
    limits = spec["budget"]
    if budget is not None:
        limits["experiments"] = budget
    if rounds is not None:
        spec["rounds"] = rounds
    _integer(spec["first_seed"], "first_seed", 0)
    _integer(spec["rounds"], "rounds")
    _integer(spec["folds"], "folds", contract["acceptance_gate"]["min_positive_folds"])
    _integer(limits["experiments"], "experiments", 2)
    if limits["experiments"] > plan_size:
        raise ValueError("Experiment budget exceeds fixed plan length")
    _integer(limits["max_calls"], "max_calls", limits["experiments"] - 1)
    _integer(limits["max_retries"], "max_retries", 0)
    _integer(limits["max_total_tokens"], "max_total_tokens")
    _integer(limits["max_output_tokens"], "max_output_tokens")
    _integer(spec["synthetic"]["seed"], "synthetic.seed", 0)
    _integer(spec["synthetic"]["n_assets"], "synthetic.n_assets", 4)
    _integer(spec["synthetic"]["n_days"], "synthetic.n_days")
    if not isinstance(spec["windows"], list) or not spec["windows"]:
        raise ValueError("Protocol requires at least one window")
    ids = set()
    last_end = ""
    cutoff = min(contract["maximum_development_date"], contract["splits"]["valid"][1])
    for window in spec["windows"]:
        name = window["id"]
        if not isinstance(name, str) or not name.strip() or name in ids:
            raise ValueError("Window identifiers must be unique and nonempty")
        ids.add(name)
        start, end = _period(window["inner"])
        outer_start, outer_end = _period(window["outer"])
        if not contract["splits"]["train"][0] <= start < end < outer_start < outer_end <= cutoff:
            raise ValueError(f"{name}: require inner < outer within development dates")
        if outer_start < contract["splits"]["valid"][0] or outer_start <= last_end:
            raise ValueError(f"{name}: outer windows must be chronological, disjoint and within validation")
        last_end = outer_end
    return spec


def resolve_windows(panel: MarketPanel, protocol: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate every fold before the first planner call. Allow weekends at the boundaries."""
    windows = []
    for window in protocol["windows"]:
        folds = {}
        for label in ("inner", "outer"):
            start, end = window[label]
            slices = walk_forward_fold_slices(
                panel.dates, valid_start=start, valid_end=end, n_folds=protocol["folds"],
            )
            first = date.fromisoformat(slices[0]["eval_start_date"])
            last = date.fromisoformat(slices[-1]["eval_end_date"])
            if (first - date.fromisoformat(start)).days > 7 or (date.fromisoformat(end) - last).days > 7:
                raise ValueError(f"{window['id']}: incomplete {label} market data")
            folds[label] = slices
        windows.append({
            "id": window["id"], "inner_folds": folds["inner"], "outer_folds": folds["outer"],
            "nested_split": {
                "inner_train": [panel.dates[0], folds["inner"][0]["train_end_date"]],
                "inner_valid_visible": window["inner"], "outer_blind_unseen": window["outer"],
            },
        })
    return windows


def panel_through(panel: MarketPanel, end_idx: int) -> MarketPanel:
    """Materialize only bars available to this phase, even for the canary and factor builders."""
    stop = end_idx + 1
    arrays = {key: getattr(panel, key)[:stop].copy() for key in ("close", "open_", "high", "low", "volume")}
    return replace(panel, dates=panel.dates[:stop], max_date_enforced=panel.dates[end_idx], **arrays)
