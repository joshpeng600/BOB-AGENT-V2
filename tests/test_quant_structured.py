"""Structured proposal decoder, independent validation and four-arm isolation."""
from __future__ import annotations

import io
import json
import os
import random
import unittest
from pathlib import Path
from unittest.mock import patch

from src.quant.benchmark_protocol import protocol_hash
from src.quant.planner import (
    LLMOneShotPlanner, LLMQuantStrategist, PlannerLimits, ProposalValidationError, validate_quant_proposal,
)
from src.quant.proposal_format import FORMAT, parse_structured, strategy_key
from tools import agent_value_benchmark as study
from tools.quant_decoder import TEXT, proposal_grammar, token_choices

ROOT = Path(__file__).resolve().parents[1]
BASE = {**study.DEFAULT_RESEARCH_PLAN[0], "decision": "BASELINE", "canary_audit": {"passed": True},
        "metrics": {"net_sharpe": 0.02, "rank_ic": 0.03, "max_drawdown": 0.01, "daily_turnover": 0.01}}
FIRST = {**study.DEFAULT_RESEARCH_PLAN[1], "decision": "KEEP", "canary_audit": {"passed": True},
         "metrics": {"net_sharpe": 4.8123}, "reflection": "secret observation"}
LIMITS = PlannerLimits(9, 24000, 2048)


def proposal(strategy):
    return {"name": "case_1", "single_change": "factor", "hypothesis": "trend", "strategy": strategy}


def constraint(count=0):
    return {"format": FORMAT, "batch_size": count, "prior": [BASE["strategy"]]}


class StructuredTests(unittest.TestCase):
    def test_strict_schema_rejects_coercion_repeated_keys_and_trailing_prose(self):
        s = BASE["strategy"]
        text = json.dumps(proposal(s))
        self.assertEqual(parse_structured(text, 0), proposal(s))
        for raw in (text + " prose", text.replace('"name":', '"name":"alias","name":'),
                    json.dumps({"extra": 1, **proposal(s)}), json.dumps([proposal(s)]),
                    json.dumps({"proposals": [proposal(s)]})):
            with self.assertRaises(ValueError):
                parse_structured(raw, 0)
        for field, value in (("ema_span", True), ("ema_span", 1.5), ("rebalance_buffer", float("nan")),
                             ("rebalance_buffer", "0.1"), ("unrecognized", 5)):
            with self.assertRaises(ValueError):
                parse_structured(json.dumps(proposal(dict(s, **{field: value}))), 0)
        with self.assertRaises(ValueError):
            parse_structured(json.dumps({"proposals": [proposal(s)]}), 2)

    def test_semantic_keys_cover_permutation_scale_defaults_and_direction(self):
        self.assertEqual(strategy_key(BASE["strategy"]), strategy_key({"kind": "single_factor", "factor": "mom_20d"}))
        a = {"kind": "weighted_blend", "weights": {"rev_5d": 0.3, "mom_20d": -0.6}}
        b = {"kind": "weighted_blend", "weights": {"mom_20d": -2, "rev_5d": 1}}
        self.assertEqual(strategy_key(a), strategy_key(b))
        self.assertNotEqual(strategy_key(a), strategy_key(dict(b, weights={"rev_5d": -1, "mom_20d": 2})))
        ridge = {"kind": "walk_forward_ridge", "factors": ["rev_5d", "mom_20d"]}
        self.assertEqual(strategy_key(ridge), strategy_key(dict(ridge, factors=ridge["factors"][::-1])))
        self.assertNotEqual(strategy_key(ridge), strategy_key(dict(ridge, horizon=10)))
        for invalid in ({**BASE["strategy"], **ridge, "ridge_alpha": 25, "horizon": 5, "factors": ["rev_5d"] * 2},
                        {**BASE["strategy"], **a, "weights": {"rev_5d": 0.0, "mom_20d": 1}}):
            invalid.pop("factor")
            with self.assertRaises(ValueError):
                parse_structured(json.dumps(proposal(invalid)), 0)

    def test_generated_paths_are_valid_for_all_kinds_and_cannot_repeat_canonical_keys(self):
        kinds = set()
        for seed in range(32):
            randomizer = random.Random(seed)
            grammar = proposal_grammar(constraint(7))
            options = next(grammar)
            parts = []
            while True:
                piece = 'alpha"' if options is TEXT else randomizer.choice(options)
                parts.append(piece)
                try:
                    options = grammar.send(piece)
                except StopIteration:
                    break
            items = parse_structured("".join(parts), 7)["proposals"]
            seen = {strategy_key(BASE["strategy"])}
            for item in items:
                strategy = validate_quant_proposal(item, experiment_id="qexp_001")["strategy"]
                kinds.add(strategy["kind"])
                key = strategy_key(strategy)
                self.assertNotIn(key, seen)
                seen.add(key)
        self.assertEqual(kinds, {"single_factor", "weighted_blend", "walk_forward_ridge"})

    def test_token_mask_prevents_baseline_and_in_batch_repeats_even_with_same_preferences(self):
        class CharacterTokenizer:
            eos_token_ids = {-1}

            @staticmethod
            def encode(s, **_):
                return list(map(ord, s))

        # The same greedy preference at every step must still yield seven distinct proposals.
        prior = dict(BASE["strategy"], factor=study.CAUSAL_FACTOR_CATALOG[0])
        request = {**constraint(7), "prior": [prior]}
        decoder = token_choices(CharacterTokenizer(), proposal_grammar(request), (ord("X"),))
        choices = next(decoder)
        output = []
        for _ in range(4000):
            if -1 in choices:
                break
            pick = ord('"') if choices == (ord("X"), ord('"')) else choices[0]
            output.append(chr(pick))
            choices = decoder.send(pick)
        self.assertEqual(choices, (-1,))
        proposals = parse_structured("".join(output), 7)["proposals"]
        self.assertEqual(len({strategy_key(prior), *(strategy_key(p["strategy"]) for p in proposals)}), 8)

    def test_one_shot_rejects_scaled_duplicates_and_noncausal_factors_even_when_typed(self):
        common = {**BASE["strategy"], "kind": "weighted_blend"}
        del common["factor"]
        a = proposal(dict(common, weights={"rev_5d": 0.3, "mom_20d": 0.6}))
        b = proposal(dict(common, weights={"mom_20d": 2, "rev_5d": 1}))
        bad = proposal(dict(BASE["strategy"], factor="leaky_future_return"))
        for other in (b, bad, proposal(BASE["strategy"])):
            planner = LLMOneShotPlanner(structured=True, limits=LIMITS, max_retries=0,
                                        invoker=lambda _: (json.dumps({"proposals": [a, other]}), {"total_tokens": 67}))
            with self.assertRaises(ProposalValidationError):
                planner.propose_plan(eda={}, baseline_record=BASE, n_proposals=2)
            self.assertEqual(planner.tokens_used, 67)
            self.assertEqual(planner.call_log[0]["status"], "invalid_proposal")

    def test_no_feedback_never_sends_results_in_prompt_or_mask_and_no_unmetered_fallback(self):
        for arm in ("llm_no_feedback", "llm_adaptive"):
            requests = []

            def invoke(request, **_):
                requests.append(json.loads(request.data))
                response = {
                    "choices": [{"message": {"content": json.dumps(proposal(study.DEFAULT_RESEARCH_PLAN[2]["strategy"]))}}],
                    "usage": {"prompt_tokens": 18, "completion_tokens": 10, "total_tokens": 28},
                }
                if len(requests) > 1:
                    response["proposal_format"] = FORMAT
                return io.BytesIO(json.dumps(response).encode())

            history = study._planner_history(arm, [BASE, FIRST])
            with patch.dict(os.environ, {"BOB_AGENT_API_BASE_URL": "http://127.0.0.1:58461/v1"}), \
                    patch("src.quant.planner.urllib.request.urlopen", side_effect=invoke):
                planner = LLMQuantStrategist(structured=True, limits=LIMITS, seed=17)
                _, usage = planner.propose(eda={}, history=history, experiment_id="qexp_002")
            self.assertEqual(usage["total_tokens"], 56)
            self.assertEqual([r["status"] for r in planner.call_log], ["invalid_proposal", "accepted"])
            for request in requests:
                self.assertEqual(request["bob_quant"], {**constraint(), "prior": [BASE["strategy"], FIRST["strategy"]]})
                self.assertEqual("secret observation" in json.dumps(request), arm == "llm_adaptive")

    def test_frozen_format_changes_digest_and_mock_control_remains_paired(self):
        options = dict(synthetic=True, mock_llm=True, persist_outputs=False, budget=3, rounds=1, structured=True)
        report = study.run_agent_value_benchmark(ROOT, **options)
        spec = report["protocol"].copy()
        self.assertEqual(spec.pop("proposal_format"), FORMAT)
        self.assertEqual(report["matched_feedback_pairs"], 3)
        self.assertEqual(report["causal_contrasts"][study.FEEDBACK], 0)
        self.assertNotEqual(report["protocol_sha256"], protocol_hash(spec))
        with patch.object(study, "_run_window") as search:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                study.run_agent_value_benchmark(ROOT, expected_protocol_sha256=protocol_hash(spec), **options)
            search.assert_not_called()
