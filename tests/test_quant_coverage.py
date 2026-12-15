"""Independent switches, generation bounds, feedback audit and schedule tests."""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.quant.planner import CoveragePlanner, PlannerLimits, ProposalValidationError, validate_quant_proposal
from src.quant.proposal_format import FORMAT, parse_structured
from src.quant.search_policy import (
    CONTROLS, EXTRA_ARMS, SCHEDULE, assess_target, design, feedback_target, policy_for, search_prompt, signature,
)
from tools import agent_value_benchmark as study
from tools.feedback_tables import build_tables
from tools.quant_decoder import TEXT, proposal_grammar

ROOT = Path(__file__).resolve().parents[1]
BASE = {**study.DEFAULT_RESEARCH_PLAN[0], "decision": "BASELINE",
        "metrics": {"net_sharpe": 0.2, "daily_turnover": 0.3, "max_drawdown": 0.1, "rank_ic": 0.001}}
LAST = {**study.DEFAULT_RESEARCH_PLAN[1], "decision": "REJECT", "failed_checks": ["rank_ic_pass"],
        "metrics": {**BASE["metrics"], "rank_ic": -0.987654}, "reflection": "private"}


def decode(generator, choose):
    fragments = []
    options = next(generator)
    while True:
        s = 'alpha"' if options is TEXT else choose(options)
        fragments.append(s)
        try:
            options = generator.send(s)
        except StopIteration:
            return "".join(fragments)


class CoverageTests(unittest.TestCase):
    def test_exactly_one_switch_differs_in_each_contrast(self):
        designs = design()["arms"]
        for feature, arm in CONTROLS.items():
            self.assertEqual({k for k, v in designs["llm_adaptive"].items() if v != designs[arm][k]}, {feature})
        with self.assertRaises(ValueError):
            policy_for("unregistered")

    def test_feedback_is_projected_and_unchanged_prompt_for_structure_ablation(self):
        def prompt(arm, records):
            return search_prompt(policy_for(arm), records, {}, [], 0, "repair")
        self.assertEqual(prompt("llm_adaptive", [BASE]), prompt("llm_no_feedback", [BASE]))
        history = [BASE, LAST]
        blind = prompt("llm_no_feedback", history)
        adaptive = prompt("llm_adaptive", history)
        self.assertEqual(adaptive, prompt("without_structure", history))
        for phrase in ("rank_ic_pass", "rotate_factors", "-0.987654"):
            self.assertNotIn(phrase, blind)
            self.assertIn(phrase, adaptive)
        self.assertIn("rev_5d", blind)
        self.assertNotIn("private", adaptive)
        self.assertIsNone(feedback_target([BASE]))

    def test_obeying_action_is_different_from_improving_the_target(self):
        target = feedback_target([BASE, LAST])
        blend = dict(kind="weighted_blend", weights={"low_vol_20d": 1, "mom_20d": 1})
        result = assess_target(target, LAST["strategy"], blend, {"rank_ic": -0.99})
        self.assertTrue(result["followed"])
        self.assertFalse(result["improved"])
        blend["weights"]["rev_5d"] = 1
        result = assess_target(target, LAST["strategy"], blend, None)
        self.assertIsNone(result["improved"])
        self.assertFalse(result["followed"])
        high = dict(LAST, failed_checks=["turnover_pass"])
        target = feedback_target([BASE, high])
        result = assess_target(target, high["strategy"], dict(high["strategy"], ema_span=10), {"daily_turnover": 0.2})
        self.assertTrue(result["followed"] and result["improved"])
        self.assertEqual(feedback_target([BASE, dict(LAST, failed_checks=[], decision="KEEP")])["action"], "retain_signal")

    def test_feasible_rotation_when_no_disjoint_blend_or_ridge_exists(self):
        # Ten used factors leave just one fresh factor. Ridge needs at least two.
        names = study.CAUSAL_FACTOR_CATALOG
        wide = dict(LAST, strategy={"kind": "weighted_blend", "weights": {f: 1 for f in names[:-1]}})
        history = [BASE, LAST, wide]
        focus = feedback_target(history)
        self.assertEqual(focus["overlap"]["walk_forward_ridge"], [1, 1])
        for dedup in (True, False):
            constraint = {"format": FORMAT, "prior": [r["strategy"] for r in history], "batch_size": 0,
                          "coverage": {"dedup": dedup, "focus": focus}}
            for choose in (lambda x: x[0], lambda x: x[-1]):
                doc = parse_structured(decode(proposal_grammar(constraint), choose), 0)
                self.assertIn(names[-1], doc["strategy"]["factors"])
                self.assertEqual(len(doc["strategy"]["factors"]), 2)
                self.assertTrue(assess_target(focus, wide["strategy"], doc["strategy"], None)["followed"])

    def test_rollout_covers_every_slot_with_feasible_instructions(self):
        for seed in range(12):
            history = [BASE]
            rng = random.Random(seed)
            for i in range(7):
                focus = feedback_target(history)
                constraint = {"format": FORMAT, "prior": [r["strategy"] for r in history], "batch_size": 0,
                              "coverage": {"dedup": True, "focus": focus}}
                doc = parse_structured(decode(proposal_grammar(constraint), rng.choice), 0)
                item = validate_quant_proposal(doc, experiment_id=f"qexp_{i+1:03d}")
                if focus:
                    event = assess_target(focus, history[-1]["strategy"], item["strategy"], BASE["metrics"])
                    self.assertTrue(event["followed"])
                checks = rng.choice([[], ["rank_ic_pass"], ["max_drawdown_pass"], ["turnover_pass"]])
                history.append(dict(item, metrics=BASE["metrics"], failed_checks=checks,
                                    decision="REJECT" if checks else "KEEP"))

    def test_mask_reserves_new_signal_sets_under_repeated_and_random_preferences(self):
        constraint = {"format": FORMAT, "prior": [BASE["strategy"]], "batch_size": 7, "coverage": {"dedup": True}}
        for choose in (lambda x: x[0], lambda x: x[-1], *(random.Random(i).choice for i in range(15))):
            doc = parse_structured(decode(proposal_grammar(constraint), choose), 7)
            keys = [signature(BASE["strategy"])]
            for slot, item in zip(SCHEDULE, doc["proposals"]):
                key = signature(validate_quant_proposal(item, experiment_id="qexp_001")["strategy"])
                self.assertIn(slot, ("any", key[0]))
                self.assertNotIn(key, keys)
                keys.append(key)
        constraint["coverage"]["dedup"] = False
        items = parse_structured(decode(proposal_grammar(constraint), lambda x: x[0]), 7)["proposals"]
        self.assertEqual(signature(items[0]["strategy"]), signature(items[3]["strategy"]))

    def test_unconstrained_still_checks_family_novelty_and_safety(self):
        def run(arm, strategy):
            doc = dict(name="test", hypothesis="test", single_change="test", strategy=strategy)
            planner = CoveragePlanner(policy=policy_for(arm), limits=PlannerLimits(9, 24000, 2048), max_retries=0,
                                      invoker=lambda _: (json.dumps(doc), {"total_tokens": 101}))
            return planner.propose(eda={}, history=[BASE], experiment_id="qexp_001")
        duplicate = dict(BASE["strategy"], ema_span=18)
        with self.assertRaisesRegex(ProposalValidationError, "Repeated factor set"):
            run("without_structure", duplicate)
        self.assertEqual(run("without_dedup", duplicate)[0]["strategy"], duplicate)
        for arm in (*EXTRA_ARMS, "llm_adaptive"):
            with self.assertRaisesRegex(ProposalValidationError, "disallowed"):
                run(arm, dict(duplicate, factor="leaky_future_return"))
            with self.assertRaisesRegex(ProposalValidationError, "Expected single_factor"):
                run(arm, study.DEFAULT_RESEARCH_PLAN[5]["strategy"])

    def test_complete_mock_search_includes_extra_controls_before_scoring(self):
        spec = json.loads((ROOT / "configs/benchmarks/agent_value_v2.json").read_text())
        spec["windows"] = spec["windows"][:1]
        started = []
        make, score = study._make_planner, study._score_selection

        def make_spy(arm, *args):
            started.append(arm)
            return make(arm, *args)

        def score_spy(*args):
            self.assertEqual(started, list(study.ARMS[1:] + EXTRA_ARMS))
            return score(*args)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(spec))
            with patch.object(study, "_make_planner", make_spy), patch.object(study, "_score_selection", score_spy):
                report = study.run_agent_value_benchmark(ROOT, synthetic=True, mock_llm=True, diverse_study=True,
                                                         rounds=1, protocol_path=path, persist_outputs=False)
        self.assertEqual(report["ablation_status"], "completed")
        self.assertEqual(report["protocol"]["search_design"], design())
        self.assertEqual(build_tables(report)[0][0]["paired_sharpe_delta"],
                         study.paired_deltas(report["per_round"][0])[study.FEEDBACK])
        row = report["per_round"][0]
        for arm in (*study.ARMS[1:], *EXTRA_ARMS):
            iterations = row[arm]["iterations"]
            self.assertEqual(len(iterations), 8)
            self.assertEqual(sum("feedback_test" in item for item in iterations), 6 if policy_for(arm).feedback else 0)
            self.assertEqual(row[arm]["actual_calls"], 1 if arm == "llm_oneshot" else 7)
