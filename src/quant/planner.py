"""Dual-mode Quant Strategist: LLM-driven dynamic proposal generator + strict schema validator."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.quant.evaluator import VALID_WEIGHTING_MODES
from src.quant.factors import REGISTERED_FACTORS
from src.quant.proposal_format import FORMAT, parse_structured, strategy_key
from src.quant.search_policy import FACTOR_NAMES, SCHEDULE, SearchPolicy, assess_target, feedback_target, search_prompt, signature
from tools.orchestrator.backends import get_agent_backend
from tools.orchestrator.constants import CycleError


CAUSAL_FACTOR_CATALOG = FACTOR_NAMES
SUPPORTED_STRATEGY_KINDS = ("single_factor", "weighted_blend", "walk_forward_ridge")


class ProposalValidationError(ValueError):
    """Raised when an LLM-generated quant strategy proposal fails schema or safety checks."""


@dataclass(frozen=True)
class PlannerLimits:
    """Shared per-arm limits, including repair calls and rejected responses."""

    max_calls: int
    max_total_tokens: int
    max_output_tokens: int


class PlannerBudgetError(RuntimeError):
    """An exhausted or unmetered request cannot contribute a proposal."""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a single JSON object from raw LLM stdout or a fenced markdown block."""
    text = str(raw_text or "").strip()
    if not text:
        raise ProposalValidationError("empty response from strategist backend")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else text
    if not fenced:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ProposalValidationError(f"invalid JSON proposal: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ProposalValidationError("proposal root must be a JSON object")
    return parsed


def validate_quant_proposal(
    doc: Mapping[str, Any],
    *,
    experiment_id: str,
    allow_leaky_control: bool = False,
) -> dict[str, Any]:
    """Fail-closed validation of an autonomous quant proposal against safe parameter bounds."""
    if not isinstance(doc, Mapping):
        raise ProposalValidationError("proposal must be an object")

    name = str(doc.get("name", "")).strip()
    if not name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,63}", name):
        raise ProposalValidationError(f"invalid proposal name: {name!r}")
    hypothesis = str(doc.get("hypothesis", "")).strip()
    single_change = str(doc.get("single_change", "")).strip()
    if not hypothesis or not single_change:
        raise ProposalValidationError("proposal requires non-empty hypothesis and single_change")

    raw_strategy = doc.get("strategy")
    if not isinstance(raw_strategy, Mapping):
        raise ProposalValidationError("proposal.strategy must be an object")

    kind = str(raw_strategy.get("kind", "")).strip()
    if kind not in SUPPORTED_STRATEGY_KINDS:
        raise ProposalValidationError(
            f"unsupported strategy.kind {kind!r}; allowed: {SUPPORTED_STRATEGY_KINDS}"
        )

    ema_span = int(raw_strategy.get("ema_span", 1))
    if not 1 <= ema_span <= 30:
        raise ProposalValidationError("strategy.ema_span must be between 1 and 30")
    rebalance_buffer = float(raw_strategy.get("rebalance_buffer", 0.0))
    if not 0.0 <= rebalance_buffer <= 0.8:
        raise ProposalValidationError("strategy.rebalance_buffer must be between 0.0 and 0.8")
    weighting_mode = str(raw_strategy.get("weighting_mode", "equal")).strip()
    if weighting_mode not in VALID_WEIGHTING_MODES:
        raise ProposalValidationError(
            f"strategy.weighting_mode must be one of {VALID_WEIGHTING_MODES}"
        )

    allowed_factors = set(REGISTERED_FACTORS if allow_leaky_control else CAUSAL_FACTOR_CATALOG)
    clean_strategy: dict[str, Any] = {
        "kind": kind,
        "ema_span": ema_span,
        "rebalance_buffer": round(rebalance_buffer, 4),
        "weighting_mode": weighting_mode,
    }

    if kind == "single_factor":
        factor = str(raw_strategy.get("factor", "")).strip()
        if not factor and isinstance(raw_strategy.get("factors"), list) and len(raw_strategy["factors"]) == 1:
            factor = str(raw_strategy["factors"][0]).strip()
        if factor not in allowed_factors:
            raise ProposalValidationError(
                f"unknown or disallowed factor {factor!r}; allowed: {sorted(allowed_factors)}"
            )
        clean_strategy["factor"] = factor
    elif kind == "weighted_blend":
        weights = raw_strategy.get("weights")
        if not isinstance(weights, Mapping) or len(weights) < 2:
            raise ProposalValidationError("weighted_blend requires at least 2 factor weights")
        clean_weights: dict[str, float] = {}
        for fname, val in weights.items():
            if str(fname) not in allowed_factors:
                raise ProposalValidationError(f"disallowed factor in weights: {fname!r}")
            w = float(val)
            if not -5.0 <= w <= 5.0:
                raise ProposalValidationError(f"weight out of range [-5, 5] for {fname!r}")
            clean_weights[str(fname)] = w
        clean_strategy["weights"] = clean_weights
    elif kind == "walk_forward_ridge":
        factors = raw_strategy.get("factors")
        if not isinstance(factors, list) or len(factors) < 2:
            raise ProposalValidationError("walk_forward_ridge requires a list of at least 2 factors")
        clean_factors: list[str] = []
        for fname in factors:
            if str(fname) not in allowed_factors:
                raise ProposalValidationError(f"disallowed factor in factors: {fname!r}")
            if str(fname) not in clean_factors:
                clean_factors.append(str(fname))
        ridge_alpha = float(raw_strategy.get("ridge_alpha", 25.0))
        if not 0.1 <= ridge_alpha <= 500.0:
            raise ProposalValidationError("ridge_alpha must be between 0.1 and 500.0")
        horizon = int(raw_strategy.get("horizon", 5))
        if not 1 <= horizon <= 30:
            raise ProposalValidationError("horizon must be between 1 and 30")
        clean_strategy["factors"] = clean_factors
        clean_strategy["ridge_alpha"] = ridge_alpha
        clean_strategy["horizon"] = horizon

    return {
        "experiment_id": experiment_id,
        "name": name,
        "single_change": single_change,
        "hypothesis": hypothesis,
        "reasoning": str(doc.get("reasoning", "")).strip(),
        "strategy": clean_strategy,
    }


def build_strategist_prompt(
    *,
    eda: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    experiment_id: str,
    available_factors: Sequence[str] = CAUSAL_FACTOR_CATALOG,
    repair_error: str | None = None,
) -> str:
    """Construct a compact, token-efficient prompt for an LLM Quant Strategist."""
    compact_history = []
    for record in history[-6:]:
        entry = {"experiment_id": record["experiment_id"], "strategy": record.get("strategy", {})}
        # The sequential control supplies only proposal identities and parameters after step 0.
        if "decision" in record:
            metrics = record.get("metrics") or {}
            entry.update({
                "name": record["name"], "decision": record["decision"],
                "canary_passed": bool(record["canary_audit"]["passed"]),
                "net_sharpe": metrics.get("net_sharpe"), "dsr": metrics.get("deflated_sharpe_ratio"),
                "rank_ic": metrics.get("rank_ic"), "max_drawdown": metrics.get("max_drawdown"),
                "daily_turnover": metrics.get("daily_turnover"), "reflection": record.get("reflection", ""),
            })
        compact_history.append(entry)
    lines = [
        "You are Role A/D Quant Research Strategist inside BOB-Quant.",
        "Propose ONE single-variable, strictly causal cross-sectional ETF alpha experiment.",
        "Hard rules: NEVER use future information; test set is locked (test_access=false); "
        "optimize net-of-cost OOS Sharpe across Walk-Forward folds while controlling turnover and drawdown.",
        f"Target experiment_id: {experiment_id}",
        f"Available causal factors: {list(available_factors)}",
        f"Supported strategy kinds: {list(SUPPORTED_STRATEGY_KINDS)}",
        f"Supported weighting_mode: {list(VALID_WEIGHTING_MODES)} (equal or inv_vol risk-parity)",
        f"Train-only EDA: {json.dumps(eda, ensure_ascii=False)}",
        f"Recent iteration history: {json.dumps(compact_history, ensure_ascii=False)}",
        "Return ONLY a valid JSON object (no prose) with keys: name, single_change, hypothesis, reasoning, strategy.",
        "Exact strategy schemas by kind:",
        '  1) single_factor: {"kind": "single_factor", "factor": "<one_factor_from_list>", "ema_span": 10, "rebalance_buffer": 0.30, "weighting_mode": "inv_vol"}',
        '  2) weighted_blend: {"kind": "weighted_blend", "weights": {"mom_252d_skip21": 0.6, "crash_protected_mom_12m": 0.4}, "ema_span": 10, "rebalance_buffer": 0.30, "weighting_mode": "inv_vol"}',
        '  3) walk_forward_ridge: {"kind": "walk_forward_ridge", "factors": ["mom_252d_skip21", "crash_protected_mom_12m"], "ridge_alpha": 40.0, "horizon": 10, "ema_span": 10, "rebalance_buffer": 0.30, "weighting_mode": "inv_vol"}',
    ]
    if repair_error:
        lines.append(
            f"Your previous proposal failed validation with error: {repair_error}. "
            "Fix the JSON strictly and return ONLY a valid JSON object."
        )
    return "\n".join(lines)


class LLMQuantStrategist:
    """Autonomous LLM-backed Quant strategist with schema validation, retry repair, and token tracking."""

    def __init__(
        self,
        *,
        backend_name: str = "http_api",
        repo_root: Path | None = None,
        max_retries: int = 2,
        invoker: Callable[[str], tuple[str, dict[str, int]]] | None = None,
        limits: PlannerLimits | None = None,
        seed: int | None = None,
        model: str | None = None,
        structured: bool = False,
    ) -> None:
        self.backend_name = backend_name
        self.repo_root = (repo_root or Path.cwd()).resolve()
        self.max_retries = max(0, int(max_retries))
        self._invoker = invoker
        self.limits = limits
        self.seed = seed
        self.model = model
        self.structured = structured
        self.call_log: list[dict[str, Any]] = []

    @property
    def tokens_used(self) -> int:
        return sum(row["total_tokens"] for row in self.call_log)

    def _invoke_http_api(self, prompt: str, constraint: dict | None = None) -> tuple[str, dict[str, int]]:
        api_key = (
            os.environ.get("BOB_AGENT_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        ).strip()
        base_url = (
            os.environ.get("BOB_AGENT_API_BASE_URL")
            or ("https://api.openai.com/v1" if api_key else "")
        ).strip().rstrip("/")
        if not base_url:
            raise CycleError(
                "http_api planner requires OPENAI_API_KEY (or BOB_AGENT_API_BASE_URL + BOB_AGENT_API_KEY). "
                "Export your key or use --planner rule for offline deterministic mode."
            )
        model = self.model or os.environ.get("BOB_AGENT_API_MODEL", "").strip() or "gpt-4.1-mini"
        if self.limits:
            max_tokens = min(self.limits.max_output_tokens, self.limits.max_total_tokens - self.tokens_used)
        else:
            max_tokens = int(os.environ.get("BOB_AGENT_API_MAX_TOKENS", "2048"))
        url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        body = json.dumps(
            {
                "model": model,
                **({"bob_quant": constraint} if constraint else {}),
                "temperature": 0.2,
                **({"seed": self.seed} if self.seed is not None else {}),
                "max_tokens": max_tokens,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a strict quantitative research strategist. Reply with valid JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        data: dict[str, Any] | None = None
        last_exc: Exception | None = None
        # Metered benchmarks must surface every HTTP attempt, including gateway failures.
        transport_retries = 0 if self.limits else 2
        for attempt in range(transport_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                last_exc = CycleError(f"http_api returned HTTP {exc.code}: {detail}")
                if exc.code in {502, 503, 504} and attempt < transport_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_exc from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_exc = CycleError(f"http_api request failed: {exc}")
                if attempt < transport_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_exc from exc
        if not isinstance(data, dict):
            raise last_exc or CycleError("http_api returned no JSON object")

        choices = data.get("choices") or []
        content = ""
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message") or {}
            content = str(msg.get("content", "")) if isinstance(msg, Mapping) else ""
        raw_usage = data.get("usage") or {}
        if not isinstance(raw_usage, Mapping):
            raise CycleError("invalid token usage")
        try:
            in_tok = int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0)
            out_tok = int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0)
            tot_tok = int(raw_usage.get("total_tokens") or (in_tok + out_tok))
        except (ValueError, TypeError, OverflowError) as exc:
            raise CycleError("invalid token usage") from exc
        if constraint and data.get("proposal_format") != FORMAT:
            # Charge the response even if the server silently ignored constrained decoding.
            content = ""
        return content, {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
        }

    def _call_backend(self, prompt: str, constraint: dict | None = None) -> tuple[str, dict[str, int]]:
        if self._invoker is not None:
            return self._invoker(prompt)
        backend = get_agent_backend(self.backend_name)
        if backend.name == "http_api":
            return self._invoke_http_api(prompt, constraint)

        executable = backend.find_executable()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            schema_path = tmp_dir / "proposal_schema.json"
            schema_path.write_text("{}", encoding="utf-8")
            out_path = tmp_dir / "proposal.json"
            cmd = backend.build_command(
                executable=executable,
                worktree=self.repo_root,
                schema=schema_path,
                last_message=out_path,
                session_id=None,
            )
            proc = subprocess.run(
                cmd,
                input=prompt,
                cwd=str(self.repo_root),
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0:
                raise CycleError(
                    f"agent backend {backend.name!r} exited with {proc.returncode}: "
                    f"{(proc.stderr or proc.stdout).strip()[:300]}"
                )
            raw = out_path.read_text(encoding="utf-8") if out_path.is_file() else proc.stdout
            usage = backend.extract_token_usage(proc.stdout)
            return raw, usage

    def _generate(
        self,
        target: str,
        prompt_for: Callable[[str | None], str],
        validate: Callable[[dict[str, Any]], Any],
        mode: str,
        prior_strategies: list,
        batch_size: int = 0,
        policy: SearchPolicy | None = None,
        focus: dict | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Record usage at the call boundary, including responses discarded during repair."""
        constraint = None
        if self.structured:
            if not self._invoker and self.backend_name != "http_api":
                raise ValueError("Structured proposals require the constrained HTTP adapter")
            constraint = {"format": FORMAT, "batch_size": batch_size, "prior": prior_strategies}
            if policy:
                constraint["coverage"] = {"dedup": policy.dedup, "focus": focus}
        errors: list[str] = []
        first_call = len(self.call_log)
        for attempt in range(1, self.max_retries + 2):
            if self.limits:
                if len(self.call_log) >= self.limits.max_calls:
                    raise PlannerBudgetError("max_calls exhausted")
                if self.tokens_used >= self.limits.max_total_tokens:
                    raise PlannerBudgetError("max_total_tokens exhausted")
            prompt = prompt_for(errors[-1] if errors else None)
            if constraint and not policy:
                prompt += ("\nUse distinct strategies, including against the baseline. Avoid repeating factors "
                           "where possible. Give a brief change and hypothesis. Omit optional reasoning.")
            row = {
                "target": target, "attempt": attempt, "status": "backend_error",
                "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "usage_known": False,
            }
            self.call_log.append(row)
            try:
                raw_text, usage = self._call_backend(prompt, constraint)
            except (CycleError, OSError, subprocess.SubprocessError, ValueError) as exc:
                # Network errors can contain response bodies. Persist only their type.
                row["error"] = type(exc).__name__
                raise
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                value = usage.get(key, 0)
                if self.limits and (type(value) is not int or value < 0):
                    raise PlannerBudgetError("invalid token usage")
                row[key] = int(value)
            row["total_tokens"] = max(row["total_tokens"], row["input_tokens"] + row["output_tokens"])
            row["usage_known"] = row["total_tokens"] > 0
            if self.limits:
                row["status"] = "budget_error"
                if not row["usage_known"]:
                    raise PlannerBudgetError("missing token usage")
                if self.tokens_used > self.limits.max_total_tokens:
                    raise PlannerBudgetError("max_total_tokens exceeded")
                if row["output_tokens"] > self.limits.max_output_tokens:
                    raise PlannerBudgetError("max_output_tokens exceeded")
            try:
                parsed = parse_structured(raw_text, batch_size) if self.structured or policy else extract_json_object(raw_text)
                result = validate(parsed)
            except (ValueError, TypeError, OverflowError) as exc:
                row.update(status="invalid_proposal", error=str(exc))
                errors.append(f"attempt {attempt} rejected: {exc}")
                continue
            row["status"] = "accepted"
            calls = self.call_log[first_call:]
            return result, {
                "planner_mode": mode, "llm_backend": self.backend_name,
                "attempts": attempt, "recovery_events": errors,
                **{key: sum(call[key] for call in calls)
                   for key in ("input_tokens", "output_tokens", "total_tokens")},
            }
        raise ProposalValidationError(f"{mode} failed after {len(errors)} attempts: {errors[-1]}")

    def _identity(self, strategy: Mapping[str, Any]):
        if self.structured:
            return strategy_key(strategy)
        return json.dumps(strategy, sort_keys=True)

    def propose(
        self,
        *,
        eda: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]],
        experiment_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        prior = {
            self._identity(r["strategy"]): r["experiment_id"]
            for r in history if isinstance(r.get("strategy"), Mapping)
        }

        def validate(parsed: dict[str, Any]) -> dict[str, Any]:
            item = validate_quant_proposal(parsed, experiment_id=experiment_id)
            key = self._identity(item["strategy"])
            if key in prior:
                raise ProposalValidationError(
                    f"duplicate strategy identical to {prior[key]}; propose a different factor, model, or parameter"
                )
            return item

        return self._generate(
            experiment_id,
            lambda error: build_strategist_prompt(
                eda=eda, history=history, experiment_id=experiment_id, repair_error=error,
            ),
            validate, "llm", [r["strategy"] for r in history if "strategy" in r],
        )


def build_oneshot_plan_prompt(
    *,
    eda: Mapping[str, Any],
    baseline_record: Mapping[str, Any],
    n_proposals: int,
    available_factors: Sequence[str] = CAUSAL_FACTOR_CATALOG,
    repair_error: str | None = None,
) -> str:
    """Build prompt asking the same LLM to write ALL N proposals upfront without feedback."""
    compact_base = {
        "experiment_id": baseline_record["experiment_id"],
        "name": baseline_record["name"],
        "net_sharpe": baseline_record["metrics"]["net_sharpe"],
        "rank_ic": baseline_record["metrics"]["rank_ic"],
        "max_drawdown": baseline_record["metrics"]["max_drawdown"],
        "daily_turnover": baseline_record["metrics"]["daily_turnover"],
        "strategy": baseline_record["strategy"],
    }
    lines = [
        "You are Role A/D Quant Research Strategist inside BOB-Quant (One-Shot Planning Control Arm).",
        f"Without seeing any future experimental outcomes, design a COMPLETE sequence of {n_proposals} DISTINCT, strictly causal cross-sectional ETF alpha experiments upfront.",
        "Hard rules: NEVER use future information; test set is locked (test_access=false); optimize net-of-cost OOS Sharpe across Walk-Forward folds while controlling turnover and drawdown.",
        f"Available causal factors: {list(available_factors)}",
        f"Supported strategy kinds: {list(SUPPORTED_STRATEGY_KINDS)}",
        f"Supported weighting_mode: {list(VALID_WEIGHTING_MODES)} (equal or inv_vol risk-parity)",
        f"Train-only EDA: {json.dumps(eda, ensure_ascii=False)}",
        f"Baseline result: {json.dumps(compact_base, ensure_ascii=False)}",
        f'Return ONLY a valid JSON object: {{"proposals": [ ... exactly {n_proposals} objects ... ]}}',
        "Each proposal object must have keys: name, single_change, hypothesis, reasoning, strategy.",
        "Exact strategy schemas by kind:",
        '  1) single_factor: {"kind": "single_factor", "factor": "<one_factor_from_list>", "ema_span": 10, "rebalance_buffer": 0.30, "weighting_mode": "inv_vol"}',
        '  2) weighted_blend: {"kind": "weighted_blend", "weights": {"mom_252d_skip21": 0.6, "crash_protected_mom_12m": 0.4}, "ema_span": 10, "rebalance_buffer": 0.30, "weighting_mode": "inv_vol"}',
        '  3) walk_forward_ridge: {"kind": "walk_forward_ridge", "factors": ["mom_252d_skip21", "crash_protected_mom_12m"], "ridge_alpha": 40.0, "horizon": 10, "ema_span": 10, "rebalance_buffer": 0.30, "weighting_mode": "inv_vol"}',
    ]
    if repair_error:
        lines.append(
            f"Your previous batch failed validation with error: {repair_error}. "
            f"Return ONLY valid JSON with key 'proposals' containing {n_proposals} distinct valid proposals."
        )
    return "\n".join(lines)


class LLMOneShotPlanner(LLMQuantStrategist):
    """Control-arm strategist: writes an entire N-step plan upfront without seeing intermediate results."""

    def propose_plan(
        self,
        *,
        eda: Mapping[str, Any],
        baseline_record: Mapping[str, Any],
        n_proposals: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        def validate(parsed: dict[str, Any]) -> list[dict[str, Any]]:
            raw_list = parsed.get("proposals")
            if (not isinstance(raw_list, list) or len(raw_list) < n_proposals
                    or (self.limits and len(raw_list) != n_proposals)):
                raise ProposalValidationError(f"expected {n_proposals} proposals")
            validated = []
            seen_keys = {self._identity(baseline_record.get("strategy", {}))}
            for idx, entry in enumerate(raw_list[:n_proposals], start=1):
                item = validate_quant_proposal(entry, experiment_id=f"qexp_{idx:03d}")
                key = self._identity(item["strategy"])
                if key in seen_keys:
                    raise ProposalValidationError(f"proposal {idx} duplicates an earlier strategy")
                seen_keys.add(key)
                validated.append(item)
            return validated

        return self._generate(
            "oneshot_plan",
            lambda error: build_oneshot_plan_prompt(
                eda=eda, baseline_record=baseline_record, n_proposals=n_proposals, repair_error=error,
            ),
            validate, "llm_oneshot", [baseline_record.get("strategy", {})], n_proposals,
        )


class CoveragePlanner(LLMOneShotPlanner):
    """Shared proposal contract for the full design and its single-switch ablations."""

    def __init__(self, *, policy: SearchPolicy, **kwargs):
        super().__init__(structured=policy.structured, **kwargs)
        self.policy = policy

    def _plan(self, eda, history, batch_size, target):
        prior = [r["strategy"] for r in history]
        offset = len(prior) - 1
        if offset < 0 or offset + (batch_size or 1) > len(SCHEDULE):
            raise ValueError("Outside the family schedule")
        focus = feedback_target(history, self.policy.dedup) if self.policy.feedback else None

        def validate(doc):
            entries = doc["proposals"] if batch_size else [doc]
            seen = {signature(s) for s in prior}
            items = []
            for index, raw in enumerate(entries, start=offset):
                item = validate_quant_proposal(raw, experiment_id=f"qexp_{index+1:03d}")
                key = signature(item["strategy"])
                if SCHEDULE[index] not in ("any", key[0]):
                    raise ProposalValidationError(f"Expected {SCHEDULE[index]} for slot {index+1}")
                if focus and not assess_target(focus, prior[-1], item["strategy"], None)["followed"]:
                    raise ProposalValidationError("Proposal violates the previous inner gate response constraint")
                if self.policy.dedup and key in seen:
                    raise ProposalValidationError(f"Repeated factor set for {key[0]}: {sorted(key[1])}")
                seen.add(key)
                items.append(item)
            return items if batch_size else items[0]

        return self._generate(
            target, lambda err: search_prompt(self.policy, history, eda, CAUSAL_FACTOR_CATALOG, batch_size, err),
            validate, "llm_oneshot" if batch_size else "llm", prior, batch_size, policy=self.policy, focus=focus,
        )

    def propose(self, *, eda, history, experiment_id):
        if experiment_id != f"qexp_{len(history):03d}":
            raise ValueError("Unexpected proposal position")
        return self._plan(eda, history, 0, experiment_id)

    def propose_plan(self, *, eda, baseline_record, n_proposals):
        if n_proposals < 1:
            raise ValueError("Expected a positive batch size")
        return self._plan(eda, [baseline_record], n_proposals, "oneshot_plan")
