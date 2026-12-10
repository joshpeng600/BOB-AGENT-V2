"""Dual-mode Quant Strategist: LLM-driven dynamic proposal generator + strict schema validator."""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.quant.evaluator import VALID_WEIGHTING_MODES
from src.quant.factors import REGISTERED_FACTORS
from tools.orchestrator.backends import get_agent_backend
from tools.orchestrator.telemetry import extract_token_usage


CAUSAL_FACTOR_CATALOG: tuple[str, ...] = tuple(
    sorted(name for name in REGISTERED_FACTORS if name != "leaky_future_return")
)
SUPPORTED_STRATEGY_KINDS = ("single_factor", "weighted_blend", "walk_forward_ridge")


class ProposalValidationError(ValueError):
    """Raised when an LLM-generated quant strategy proposal fails schema or safety checks."""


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
    compact_history = [
        {
            "experiment_id": r["experiment_id"],
            "name": r["name"],
            "decision": r["decision"],
            "canary_passed": bool(r["canary_audit"]["passed"]),
            "net_sharpe": r["metrics"]["net_sharpe"] if r.get("metrics") else None,
            "dsr": r["metrics"].get("deflated_sharpe_ratio") if r.get("metrics") else None,
            "rank_ic": r["metrics"]["rank_ic"] if r.get("metrics") else None,
            "max_drawdown": r["metrics"]["max_drawdown"] if r.get("metrics") else None,
            "daily_turnover": r["metrics"]["daily_turnover"] if r.get("metrics") else None,
            "reflection": r.get("reflection", ""),
        }
        for r in history[-6:]
    ]
    lines = [
        "You are Role A/D Quant Research Strategist inside BOB-Quant.",
        "Propose ONE single-variable, strictly causal cross-sectional ETF alpha experiment.",
        "Hard rules: NEVER use future information; test set is locked (test_access=false); "
        "optimize net-of-cost OOS Sharpe across 3 Walk-Forward folds while controlling turnover and drawdown.",
        f"Target experiment_id: {experiment_id}",
        f"Available causal factors: {list(available_factors)}",
        f"Supported strategy kinds: {list(SUPPORTED_STRATEGY_KINDS)}",
        f"Supported weighting_mode: {list(VALID_WEIGHTING_MODES)} (equal or inv_vol risk-parity)",
        f"Train-only EDA: {json.dumps(eda, ensure_ascii=False)}",
        f"Recent iteration history: {json.dumps(compact_history, ensure_ascii=False)}",
        "Return ONLY a JSON object with keys: name, single_change, hypothesis, reasoning, strategy.",
        'Example strategy: {"kind": "walk_forward_ridge", "factors": ["mom_252d_skip21", "crash_protected_mom_12m"], '
        '"ridge_alpha": 40.0, "horizon": 10, "ema_span": 10, "rebalance_buffer": 0.30, "weighting_mode": "inv_vol"}',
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
    ) -> None:
        self.backend_name = backend_name
        self.repo_root = (repo_root or Path.cwd()).resolve()
        self.max_retries = max(0, int(max_retries))
        self._invoker = invoker

    def _call_backend(self, prompt: str) -> tuple[str, dict[str, int]]:
        if self._invoker is not None:
            return self._invoker(prompt)
        backend = get_agent_backend(self.backend_name)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "proposal.json"
            result = backend.invoke(
                prompt=prompt,
                worktree=self.repo_root,
                output_last_message=out_path,
                resume_session=None,
            )
            raw = out_path.read_text(encoding="utf-8") if out_path.is_file() else result.stdout
            usage = extract_token_usage(result.stdout)
            return raw, usage

    def propose(
        self,
        *,
        eda: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]],
        experiment_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Generate and validate the next quant experiment proposal, retrying on schema errors."""
        repair_error: str | None = None
        total_tokens = 0
        input_tokens = 0
        output_tokens = 0
        attempts = 0
        recovery_events: list[str] = []

        for attempt in range(self.max_retries + 1):
            attempts = attempt + 1
            prompt = build_strategist_prompt(
                eda=eda,
                history=history,
                experiment_id=experiment_id,
                repair_error=repair_error,
            )
            raw_text, usage = self._call_backend(prompt)
            total_tokens += int(usage.get("total_tokens", 0))
            input_tokens += int(usage.get("input_tokens", 0))
            output_tokens += int(usage.get("output_tokens", 0))
            try:
                parsed = extract_json_object(raw_text)
                validated = validate_quant_proposal(parsed, experiment_id=experiment_id)
                return validated, {
                    "planner_mode": "llm",
                    "llm_backend": self.backend_name,
                    "attempts": attempts,
                    "recovery_events": recovery_events,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                }
            except ProposalValidationError as exc:
                repair_error = str(exc)
                recovery_events.append(f"attempt {attempts} rejected: {repair_error}")

        raise ProposalValidationError(
            f"LLM strategist failed after {attempts} attempts: {repair_error}"
        )
