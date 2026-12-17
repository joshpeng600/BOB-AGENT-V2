"""Development comparison of family coverage, decoding, factor-set exclusions and feedback."""
from __future__ import annotations

import json
from functools import lru_cache
from itertools import combinations
from dataclasses import asdict, dataclass

from src.quant.factors import REGISTERED_FACTORS

FACTOR_NAMES = tuple(sorted(name for name in REGISTERED_FACTORS if name != "leaky_future_return"))
SCHEDULE = ("single_factor", "weighted_blend", "walk_forward_ridge") * 2 + ("any",)
EXTRA_ARMS = ("without_structure", "without_dedup")
CONTROLS = {"structured": EXTRA_ARMS[0], "dedup": EXTRA_ARMS[1], "feedback": "llm_no_feedback"}


@dataclass(frozen=True)
class SearchPolicy:
    structured: bool
    dedup: bool
    feedback: bool


def policy_for(arm):
    if arm not in ("llm_oneshot", "llm_no_feedback", "llm_adaptive", *EXTRA_ARMS):
        raise ValueError("Unknown search arm")
    return SearchPolicy(arm != "without_structure", arm != "without_dedup",
                        arm not in ("llm_no_feedback", "llm_oneshot"))


def design():
    return {
        "version": "factor-coverage-v2", "schedule": list(SCHEDULE),
        "identity": "kind_and_unordered_factor_set_including_baseline",
        "feedback": "feasible_inner_gate_target_v2",
        "contrasts": dict(CONTROLS),
        "arms": {arm: asdict(policy_for(arm)) for arm in ("llm_oneshot", "llm_no_feedback", "llm_adaptive", *EXTRA_ARMS)},
    }


def signature(strategy):
    """Execution parameters, factor order and fitted coefficients do not confer novelty."""
    kind = strategy["kind"]
    if kind == "single_factor":
        factors = [strategy["factor"]]
    elif kind == "weighted_blend":
        factors = [k for k, weight in strategy["weights"].items() if weight]
    elif kind == "walk_forward_ridge":
        factors = strategy["factors"]
    else:
        raise ValueError("Unknown strategy kind")
    return kind, frozenset(factors)


@lru_cache(maxsize=3)
def factor_sets(kind):
    # The frozen eleven-factor catalog has 2,036 multi-factor subsets.
    sizes = (1,) if kind == "single_factor" else range(2, len(FACTOR_NAMES) + 1)
    return tuple(frozenset(group) for size in sizes for group in combinations(FACTOR_NAMES, size))


def eligible_sets(kind, excluded, focus):
    candidates = [x for x in factor_sets(kind) if x not in excluded]
    if not focus or not focus.get("overlap"):
        return candidates
    low, high = focus["overlap"][kind]
    previous = frozenset(focus["source_factors"])
    return [x for x in candidates if low <= len(previous & x) <= high]


def feedback_target(history, dedup=True):
    """Commit to an observable objective using the previous inner result, before proposing."""
    if len(history) < 2:
        return None
    last = history[-1]
    metrics = last.get("metrics")
    if not metrics:
        return None
    failed = last["failed_checks"]
    if "turnover_pass" in failed and last["strategy"]["ema_span"] < 30:
        metric, action = "daily_turnover", "increase_smoothing"
    elif "max_drawdown_pass" in failed:
        metric, action = "max_drawdown", "use_inverse_volatility"
    elif "rank_ic_pass" in failed:
        metric, action = "rank_ic", "rotate_factors"
    elif last["decision"] == "KEEP":
        metric, action = "net_sharpe", "retain_signal"
    else:
        metric, action = "net_sharpe", "rotate_factors"
    # Compute feasible instructions before generation. The free slot keeps all kinds.
    previous = signature(last["strategy"])[1]
    overlap = {}
    slot = SCHEDULE[len(history) - 1]
    seen = {signature(r["strategy"]) for r in history} if dedup else set()
    if action in ("rotate_factors", "retain_signal"):
        for kind in SCHEDULE[:3] if slot == "any" else [slot]:
            excluded = {s for k, s in seen if k == kind}
            sizes = {len(previous & s) for s in eligible_sets(kind, excluded, None)}
            if not sizes:
                raise ValueError("No feasible strategy for this family")
            if action == "rotate_factors":
                overlap[kind] = [min(sizes), min(sizes)]
            else:
                overlap[kind] = [min(1, max(sizes)), max(sizes)]
    return {"source": last["experiment_id"], "metric": metric,
            "overlap": overlap, "source_factors": sorted(previous),
            "min_ema": last["strategy"]["ema_span"] + 1 if action == "increase_smoothing" else 1,
            "direction": "lower" if metric in ("daily_turnover", "max_drawdown") else "higher",
            "reference": metrics[metric], "action": action, "failed_checks": list(failed)}


def assess_target(target, previous, strategy, metrics):
    """Record whether the proposal followed the suggestion and whether the target improved."""
    kind, new = signature(strategy)
    shared = len(signature(previous)[1] & new)
    if target["overlap"]:
        low, high = target["overlap"][kind]
        follows = low <= shared <= high
    elif target["action"] == "increase_smoothing":
        follows = strategy["ema_span"] >= target["min_ema"]
    else:
        follows = strategy["weighting_mode"] == "inv_vol"
    value = metrics[target["metric"]] if metrics else None
    better = None
    if value is not None:
        better = value > target["reference"] if target["direction"] == "higher" else value < target["reference"]
    return {**target, "shared": shared, "followed": follows, "observed": value, "improved": better}


def search_prompt(policy, history, eda, factors, batch_size, error):
    """Project an explicit allowlist. Both sequential arms see the same first prompt."""
    start = len(history) - 1
    slots = SCHEDULE[start:start + (batch_size or 1)]
    entries = []
    for index, record in enumerate(history):
        entry = {k: record[k] for k in ("experiment_id", "strategy")}
        if index == 0 or policy.feedback:
            entry.update(decision=record["decision"], metrics=record["metrics"])
        entries.append(entry)
    target = feedback_target(history, policy.dedup) if policy.feedback else None

    def compact(obj):
        return json.dumps(obj, separators=(",", ":"), allow_nan=False)

    lines = [
        "Design causal ETF strategies for higher net Sharpe with controlled turnover and drawdown. Test locked.",
        "Available factors: " + compact(factors), "Train-only EDA: " + compact(eda),
        "Previous experiments: " + compact(entries),
        'Reply with JSON only. Proposal shape: {"name":"signal_test","strategy":{...},'
        '"single_change":"Brief description of the change","hypothesis":"Why this should improve the metric"}. '
        'Use a short ASCII identifier and two nonempty strings. Never put a list, boolean or object in a text field.',
        'Strategy requires "kind", "ema_span" (integer 1-30), "rebalance_buffer" (0-0.8), '
        '"weighting_mode" ("equal" or "inv_vol").',
        'single_factor requires "factor". weighted_blend requires "weights" mapping at least two different '
        'factors to nonzero weights in [-5,5]. walk_forward_ridge requires "factors" (at least two different '
        'names), "ridge_alpha" (0.1-500) and "horizon" (integer 1-30). No other strategy fields.',
        'Return {"proposals":[...]} in this exact order: ' + compact(slots) if batch_size
        else "Return one proposal object for kind: " + slots[0],
        "The any slot allows any of the three kinds.",
    ]
    lines.append("Use all keys from the relevant strategy shape. Replace A and B with actual factor names. "
                 "Choose your own values within bounds. Keep combinations concise.")
    for kind, fields in {
        "single_factor": {"factor": "A"},
        "weighted_blend": {"weights": {"A": 0.6, "B": 0.4}},
        "walk_forward_ridge": {"factors": ["A", "B"], "ridge_alpha": 25.0, "horizon": 5},
    }.items():
        if kind in slots or "any" in slots:
            lines.append(compact(dict(kind=kind, ema_span=10, rebalance_buffer=0.3, weighting_mode="inv_vol", **fields)))
    if policy.dedup:
        lines.append("Within each kind use a new unordered factor set including against the baseline. "
                     "Changing only execution parameters or weights is a duplicate.")
    if target:
        lines.append("Next falsifiable objective relative to the last inner result: " + compact(target))
        lines.append({
            "rotate_factors": "Minimize reuse of the last rejected factors. Obey the [min,max] shared factor count by kind.",
            "retain_signal": "Transfer a promoted factor when feasible. Obey the [min,max] shared factor count by kind.",
            "increase_smoothing": "Increase EMA span to at least min_ema.",
            "use_inverse_volatility": "Use inv_vol weighting to reduce drawdown.",
        }[target["action"]] + " Explain how the change should improve the target metric.")
    if error:
        lines.append("Repair the last invalid proposal: " + error)
    return "\n".join(lines)
