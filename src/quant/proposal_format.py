"""Strict JSON wire format and strategy identity shared by planner and constrained decoder."""
from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Any, Mapping

FORMAT = "quant-json-v1"


def strategy_key(strategy: Mapping[str, Any]) -> tuple:
    """Identity under the evaluator's defaults, weight normalization and ridge column permutations."""
    kind = strategy["kind"]
    common = (kind, int(strategy.get("ema_span", 1)), round(float(strategy.get("rebalance_buffer", 0)), 4),
              strategy.get("weighting_mode", "equal"))
    if kind == "single_factor":
        return (*common, strategy["factor"])
    if kind == "walk_forward_ridge":
        return (*common, tuple(sorted(strategy["factors"])), float(strategy.get("ridge_alpha", 25)),
                int(strategy.get("horizon", 5)))
    if kind != "weighted_blend":
        raise ValueError("Unknown strategy kind")
    weights = {name: Fraction(str(weight)) for name, weight in strategy["weights"].items()}
    scale = sum(abs(w) for w in weights.values())
    if not scale:
        raise ValueError("Blend requires nonzero weights")
    return (*common, tuple(sorted((k, v / scale) for k, v in weights.items())))


def _unique_object(pairs):
    doc = {}
    for key, value in pairs:
        if key in doc:
            raise ValueError(f"Repeated JSON key: {key}")
        doc[key] = value
    return doc


def _check_proposal(item: dict) -> None:
    required = {"name", "single_change", "hypothesis", "strategy"}
    if not isinstance(item, dict) or set(item) - {"reasoning"} != required:
        raise ValueError("Invalid proposal fields")
    if any(not isinstance(v, str) or not v.strip() for k, v in item.items() if k != "strategy"):
        raise ValueError("Expected nonempty proposal text")
    s = item["strategy"]
    if not isinstance(s, dict):
        raise ValueError("Expected a strategy object")
    kind = s.get("kind")
    extra = {"single_factor": {"factor"}, "weighted_blend": {"weights"},
             "walk_forward_ridge": {"factors", "ridge_alpha", "horizon"}}
    if kind not in extra or set(s) != {"kind", "ema_span", "rebalance_buffer", "weighting_mode"} | extra[kind]:
        raise ValueError("Invalid strategy fields")
    if type(s["ema_span"]) is not int or type(s.get("horizon", 1)) is not int:
        raise ValueError("EMA and horizon must be integers")
    numbers = [s["rebalance_buffer"]]
    if kind == "weighted_blend":
        if not isinstance(s["weights"], dict) or sum(v != 0 for v in s["weights"].values()) < 2:
            raise ValueError("Need at least two nonzero weights")
        numbers.extend(s["weights"].values())
    if kind == "walk_forward_ridge":
        factors = s["factors"]
        if not isinstance(factors, list) or len(set(factors)) != len(factors):
            raise ValueError("Ridge factors must be distinct")
        numbers.append(s["ridge_alpha"])
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in numbers):
        raise ValueError("Expected finite numeric JSON values")


def parse_structured(text: str, batch_size: int) -> dict:
    """Require exactly one JSON document. Factor allowlists and bounds are checked separately."""
    if not text.strip():
        raise ValueError("Empty response or missing structured decoder acknowledgement")
    doc = json.loads(text, object_pairs_hook=_unique_object)
    if batch_size:
        if (not isinstance(doc, dict) or set(doc) != {"proposals"} or not isinstance(doc["proposals"], list)
                or len(doc["proposals"]) != batch_size):
            raise ValueError(f"Expected exactly {batch_size} proposals")
        for item in doc["proposals"]:
            _check_proposal(item)
    else:
        _check_proposal(doc)
    return doc
