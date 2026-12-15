"""Development comparison of family coverage, decoding, factor-set exclusions and feedback."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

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
        "version": "factor-coverage-v1", "schedule": list(SCHEDULE),
        "identity": "kind_and_unordered_factor_set_including_baseline",
        "feedback": "previous_inner_gate_target_v1",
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


def feedback_target(history):
    """Commit to an observable objective using the previous inner result, before proposing."""
    if len(history) < 2:
        return None
    last = history[-1]
    metrics = last.get("metrics")
    if not metrics:
        return None
    failed = last["failed_checks"]
    if "turnover_pass" in failed:
        metric, action = "daily_turnover", "increase_smoothing"
    elif "max_drawdown_pass" in failed:
        metric, action = "max_drawdown", "use_inverse_volatility"
    elif "rank_ic_pass" in failed:
        metric, action = "rank_ic", "rotate_factors"
    elif last["decision"] == "KEEP":
        metric, action = "net_sharpe", "retain_signal"
    else:
        metric, action = "net_sharpe", "rotate_factors"
    return {"source": last["experiment_id"], "metric": metric,
            "direction": "lower" if metric in ("daily_turnover", "max_drawdown") else "higher",
            "reference": metrics[metric], "action": action, "failed_checks": list(failed)}


def assess_target(target, previous, strategy, metrics):
    """Record whether the proposal followed the suggestion and whether the target improved."""
    old, new = signature(previous)[1], signature(strategy)[1]
    action = target["action"]
    follows = {
        "increase_smoothing": (strategy["ema_span"] > previous["ema_span"]
                               or strategy["rebalance_buffer"] > previous["rebalance_buffer"]),
        "use_inverse_volatility": strategy["weighting_mode"] == "inv_vol",
        "rotate_factors": old.isdisjoint(new),
        "retain_signal": not old.isdisjoint(new),
    }[action]
    value = metrics[target["metric"]] if metrics else None
    better = None
    if value is not None:
        better = value > target["reference"] if target["direction"] == "higher" else value < target["reference"]
    return {**target, "followed": follows, "observed": value, "improved": better}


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
    target = feedback_target(history) if policy.feedback else None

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
            "rotate_factors": "Try excluding all factors used in the last rejected strategy.",
            "retain_signal": "Try transferring at least one factor from the last promoted strategy.",
            "increase_smoothing": "Try increasing EMA span or buffer versus the last strategy.",
            "use_inverse_volatility": "Try inv_vol weighting to reduce drawdown.",
        }[target["action"]] + " Explain how the change should improve the target metric.")
    if error:
        lines.append("Repair the last invalid proposal: " + error)
    return "\n".join(lines)
