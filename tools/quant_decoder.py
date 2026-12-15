"""Token-level grammar for the pinned Qwen tokenizer. All allowed values are model choices."""
from __future__ import annotations

import json
import re

from src.quant.evaluator import VALID_WEIGHTING_MODES
from src.quant.planner import CAUSAL_FACTOR_CATALOG, SUPPORTED_STRATEGY_KINDS
from src.quant.proposal_format import FORMAT, strategy_key
from src.quant.search_policy import SCHEDULE, signature

# Integers, literals and punctuation use exact encodings. Text fields have a token bound.
TEXT = object()
DIGITS = tuple("0123456789")


def _number(maximum, ends, *, signed=False, precision=6):
    """Bounded decimal. The separator belongs to the last choice so no value is a prefix."""
    prefixes = [f"{i}." for i in range(maximum + 1)]
    if signed:
        prefixes += ["-" + value for value in prefixes]
    prefix = yield prefixes
    integer = abs(int(prefix[:-1]))
    fraction = ""
    while True:
        digits = DIGITS
        if integer == maximum:
            digits = ("0",)
        elif not fraction and not integer and not signed:
            # A ridge penalty must be >= 0.1.
            digits = DIGITS[1:]
        if len(fraction) == precision:
            digits = ()
        elif signed and not integer and len(fraction) == precision - 1 and not int(fraction):
            digits = DIGITS[1:]
        may_end = fraction and (not signed or integer or int(fraction))
        next_piece = yield digits + (ends if may_end else ())
        if next_piece in ends:
            return float(prefix + fraction), next_piece
        fraction += next_piece


def _viable_factors(remaining, selected, excluded):
    """A prefix is viable when at least one unused superset can still be closed."""
    if not excluded:
        return remaining
    viable = []
    for factor in remaining:
        prefix = set(selected) | {factor}
        choices = 2 ** (len(remaining) - 1) - int(len(prefix) < 2)
        blocked = sum(prefix <= used for used in excluded)
        if choices > blocked:
            viable.append(factor)
    return viable


def _strategy(seen, slot="any", supports=None):
    yield ('{"kind":',)
    kinds = SUPPORTED_STRATEGY_KINDS if slot == "any" else (slot,)
    kind = json.loads((yield tuple(map(json.dumps, kinds))))
    excluded = {names for family, names in (supports or ()) if family == kind}
    spec = {"kind": kind}
    factors = list(CAUSAL_FACTOR_CATALOG)
    if kind == "single_factor":
        yield (',"factor":',)
        factors = [f for f in factors if frozenset([f]) not in excluded]
        spec["factor"] = json.loads((yield tuple(map(json.dumps, factors))))
    else:
        blend = kind == "weighted_blend"
        yield (',"weights":{',) if blend else (',"factors":[',)
        selected = {}
        while True:
            viable = _viable_factors(factors, selected, excluded)
            factor = json.loads((yield tuple(map(json.dumps, viable))))
            factors.remove(factor)
            close = "}" if blend else "]"
            current = frozenset([*selected, factor])
            can_close = bool(selected) and current not in excluded
            can_extend = _viable_factors(factors, current, excluded)
            ends = ((",",) if can_extend else ()) + ((close,) if can_close else ())
            if blend:
                yield (":",)
                weight, delimiter = yield from _number(5, ends, signed=True)
                selected[factor] = weight
            else:
                selected[factor] = None
                delimiter = yield ends
            if delimiter == close:
                break
        if blend:
            spec["weights"] = selected
        else:
            spec["factors"] = list(selected)
            yield (',"ridge_alpha":',)
            spec["ridge_alpha"], _ = yield from _number(500, (",",))
            yield ('"horizon":',)
            spec["horizon"] = int((yield tuple(f"{n}," for n in range(1, 31)))[:-1])
    yield ('"weighting_mode":',) if kind == "walk_forward_ridge" else (',"weighting_mode":',)
    spec["weighting_mode"] = json.loads((yield tuple(map(json.dumps, VALID_WEIGHTING_MODES))))
    yield (',"rebalance_buffer":0.',)
    digits = yield DIGITS[:9]
    while True:
        piece = yield (",",) if digits == "8" or len(digits) == 4 else (*DIGITS, ",")
        if piece == ",":
            break
        digits += piece
    spec["rebalance_buffer"] = float("0." + digits)

    # Resolve uniqueness at the last choice. Every prefix still has legal continuations:
    # 30 different spans and at most 7 prior strategies in the published comparison.
    yield ('"ema_span":',)
    available = [f"{n}}}" for n in range(1, 31) if seen is None or strategy_key(dict(spec, ema_span=n)) not in seen]
    if not available:
        raise ValueError("No unused strategy continuation")
    spec["ema_span"] = int((yield available)[:-1])
    if seen is not None:
        seen.add(strategy_key(spec))
    if supports is not None:
        supports.add(signature(spec))


def proposal_grammar(constraint):
    """A new, independent grammar per request, including within-plan exclusions."""
    count, prior = constraint["batch_size"], constraint["prior"]
    if (constraint["format"] != FORMAT or type(count) is not int or not 0 <= count <= 7
            or not isinstance(prior, list) or not 1 <= len(prior) <= 7 or (count and len(prior) != 1)):
        raise ValueError("Invalid structured request")
    coverage = constraint.get("coverage")
    if coverage is not None and type(coverage.get("dedup")) is not bool:
        raise ValueError("Missing coverage policy")
    seen = {strategy_key(s) for s in prior} if coverage is None else None
    supports = {signature(s) for s in prior} if coverage and coverage["dedup"] else None
    if count:
        yield ('{"proposals":[',)
    for index in range(count or 1):
        if index:
            yield (",",)
        name = f"qexp_{len(prior) + index:03d}"
        yield ('{"name":"' + name + '","strategy":',)
        slot = SCHEDULE[len(prior) - 1 + index] if coverage else "any"
        yield from _strategy(seen, slot, supports)
        for field in ("single_change", "hypothesis"):
            yield (f',"{field}":"',)
            yield TEXT
        yield ("}",)
    if count:
        yield ("]}",)


def token_choices(tokenizer, grammar, text_tokens):
    """Translate each finite choice to a token trie. Do not use greedy string matching."""
    quote, = tokenizer.encode('"', add_special_tokens=False)
    text_or_end = (*text_tokens, quote)
    options = next(grammar)
    while True:
        if options is TEXT:
            yield text_tokens
            for _ in range(20):
                if (yield text_or_end) == quote:
                    break
            else:
                yield (quote,)
            choice = None
        else:
            paths = {tuple(tokenizer.encode(s, add_special_tokens=False)): s for s in options}
            if not paths or len(paths) != len(options):
                raise ValueError("Non-unique tokenization")
            while () not in paths:
                token = yield tuple(dict.fromkeys(path[0] for path in paths))
                paths = {p[1:]: s for p, s in paths.items() if p[0] == token}
                if not paths:
                    raise ValueError("Out-of-grammar token")
            if len(paths) != 1:
                raise ValueError("Ambiguous grammar prefix")
            choice = paths[()]
        try:
            options = grammar.send(choice)
        except StopIteration:
            # MLX prepares one extra token before the EOS is consumed.
            while True:
                yield tuple(tokenizer.eos_token_ids)


class QuantDecoder:
    """A stateless hook factory. Only the vocabulary is shared across planner calls."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.text_tokens = tuple(i for word, i in tokenizer.get_vocab().items()
                                 if re.fullmatch(r"Ġ?[A-Za-z0-9_.+-]+", word))

    def processor(self, constraint):
        import mlx.core as mx

        choices = token_choices(self.tokenizer, proposal_grammar(constraint), self.text_tokens)
        first = True

        def constrain(tokens, logits):
            nonlocal first
            allowed = next(choices) if first else choices.send(tokens[-1].item())
            first = False
            indices = mx.array(allowed)
            masked = mx.full_like(logits, -float("inf"))
            masked[:, indices] = logits[:, indices]
            return masked

        return constrain
