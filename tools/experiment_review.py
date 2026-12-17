"""Load the two adjudicated KuaiRand comparisons for the read-only review page."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


# exp_001 has multiple evaluations. Only the fresh comparison entered the final decision.
CASES = {
    "exp_001": ("exp_001_fresh_44fd36", "exp_001_fresh_44fd36_evaluation_result.md",
                "coordination/issues/exp_001_keep_decision.md"),
    "exp_002": ("exp_002_fced9a7", "exp_002_evaluation_result.md",
                "coordination/inbox/A/exp_002_cycle_decision_20260831.md"),
}


def _review(repo: Path, decision: dict[str, Any], prefix: str, note: str, decision_note: str) -> dict[str, Any]:
    exp = decision["experiment_id"]
    sources = {}

    def read(relative: str) -> str:
        path = (repo / relative).resolve()
        path.relative_to(repo.resolve())
        text = path.read_text(encoding="utf-8")
        sources[relative] = text
        return text

    spec = json.loads(read(f"experiments/{exp}.json"))
    evidence = f"coordination/inbox/E/{note}"
    if decision["e_evidence"] != evidence or not read(decision_note).strip():
        raise ValueError("Decision evidence is missing or mismatched")
    e_fields = dict(line.split("=", 1) for line in read(evidence).splitlines() if "=" in line)
    pair = {}
    for side in ("baseline", "candidate"):
        doc = json.loads(read(f"reports/evaluation/{prefix}_{side}_metrics.json"))
        m = doc["metrics"]
        if (doc["experiment_id"] != exp or doc["split"] != "valid" or doc["evaluator_role"] != "E"
                or doc["test_access"] is not False or doc["status"] != "completed"
                or doc.get("run_commit_sha", doc["commit_sha"]) != decision["producing_commit_sha"]
                or not math.isclose(m["primary"], (m["GAUC"] + m["nDCG@5"]) / 2, rel_tol=0, abs_tol=1e-12)
                or m["primary"] != decision[f"{side}_primary"]):
            raise ValueError(f"{side} metrics disagree with the recorded comparison")
        pair[side] = doc
    base, cand = pair["baseline"], pair["candidate"]
    expected_fields = {
        "ROLE": "E", "EXPERIMENT_ID": exp, "EVALUATION_COMMIT_SHA": cand["commit_sha"],
        "DATA_HASH": cand["data"]["hash"], "BASELINE_PREDICTION_HASH": base["prediction_hash"],
        "CANDIDATE_PREDICTION_HASH": cand["prediction_hash"], "test_access": "false",
    }
    if not e_fields.get("STATUS") or any(e_fields.get(k) != v for k, v in expected_fields.items()):
        raise ValueError("Independent evaluation note does not match the metrics")
    if (base["data"] != cand["data"] or base["seed"] != cand["seed"]
            or base["metrics"]["evaluator_hash"] != cand["metrics"]["evaluator_hash"]
            or base["commit_sha"] != cand["commit_sha"] or spec["experiment_id"] != exp
            or decision["test_access"] is not False
            or any(base["metrics"][k] != cand["metrics"][k] for k in ("rows", "users"))):
        raise ValueError("The two evaluations do not share their comparison inputs")
    delta = cand["metrics"]["primary"] - base["metrics"]["primary"]
    epsilon = spec["baseline"]["minimum_improvement"]
    floor = spec["baseline"]["candidate_primary_must_be_greater_than"]
    passed = delta > epsilon and cand["metrics"]["primary"] > floor
    if (not math.isclose(delta, decision["primary_delta"], abs_tol=1e-12)
            or decision["epsilon"] != epsilon or decision["decision"] != ("KEEP" if passed else "REJECT")):
        raise ValueError("Decision and recorded thresholds disagree")

    sources["coordination/experiment_history.jsonl · experiment_decision"] = json.dumps(
        decision, ensure_ascii=False, indent=2
    )
    return {
        "experiment_id": exp, "decision": decision["decision"], "evaluation_status": e_fields["STATUS"],
        "change": spec["scope"]["single_variable"],
        "baseline": base["metrics"], "candidate": cand["metrics"], "delta": delta,
        "minimum_gain": epsilon, "absolute_floor": floor,
        "champion": exp if passed else decision["retained_champion_experiment_id"],
        "run_commit": decision["producing_commit_sha"], "evaluation_commit": cand["commit_sha"],
        "data_hash": cand["data"]["hash"], "seed": cand["seed"],
        "baseline_config": base["config"], "candidate_config": cand["config"], "sources": sources,
    }


def load_experiment_reviews(repo: Path, history: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    decisions = {r["experiment_id"]: r for r in history if r.get("record_type") == "experiment_decision"}
    reviews = {}
    for exp, (prefix, note, decision_note) in CASES.items():
        try:
            reviews[exp] = _review(repo, decisions[exp], prefix, note, decision_note)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            # Partial checkouts can still show the dashboard and the other intact review.
            reviews[exp] = {"error": str(exc)}
    return reviews
