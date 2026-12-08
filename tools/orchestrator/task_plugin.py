"""Generic TaskContract & TaskAdapter plugin layer (decouples BOB-Agent from KuaiRand).

Any tabular, ranking, risk-scoring, or quant ML workflow can reuse BOB-Agent's
five-role governance control plane by providing a declarative
``governance/task_contract.json`` and registering a ``TaskAdapter`` bound to a
SHA-256 protected starter evaluation kit.
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from tools.orchestrator.constants import CycleError
from tools.orchestrator.io_utils import load_json

DEFAULT_TASK_CONTRACT_PATH = Path("governance/task_contract.json")


@dataclass(frozen=True)
class TaskContract:
    """Validated declarative task contract loaded from governance/task_contract.json."""

    task_id: str
    adapter: str
    display_name: str
    ranking_scope: str
    label_column: str
    evaluation_split: str
    test_access_allowed: bool
    primary_metric: str
    primary_definition: str
    metrics: tuple[str, ...]
    maximum_development_date: int | None
    protected_starter_dir: str
    prediction_columns: tuple[str, ...]
    raw: Mapping[str, Any]


def validate_task_contract(document: Mapping[str, Any]) -> TaskContract:
    """Fail-closed validation of a declarative task contract."""
    if not isinstance(document, Mapping):
        raise CycleError("task_contract must be a JSON object")
    required_str = (
        "task_id",
        "adapter",
        "display_name",
        "ranking_scope",
        "label_column",
        "evaluation_split",
        "primary_metric",
        "primary_definition",
        "protected_starter_dir",
    )
    for field in required_str:
        val = document.get(field)
        if not isinstance(val, str) or not val.strip():
            raise CycleError(f"task_contract.{field} must be a non-empty string")
    if document.get("evaluation_split", "").lower() == "test":
        raise CycleError("task_contract.evaluation_split must never be 'test'")
    if document.get("test_access_allowed") is not False:
        raise CycleError("task_contract.test_access_allowed must be explicitly false")

    metrics_raw = document.get("metrics")
    if not isinstance(metrics_raw, list) or not metrics_raw:
        raise CycleError("task_contract.metrics must be a non-empty list")
    pred_cols_raw = document.get("prediction_columns")
    if not isinstance(pred_cols_raw, list) or "score" not in pred_cols_raw:
        raise CycleError("task_contract.prediction_columns must be a list including 'score'")

    max_dev_raw = document.get("maximum_development_date")
    max_dev = None if max_dev_raw is None else int(max_dev_raw)
    return TaskContract(
        task_id=str(document["task_id"]),
        adapter=str(document["adapter"]),
        display_name=str(document["display_name"]),
        ranking_scope=str(document["ranking_scope"]),
        label_column=str(document["label_column"]),
        evaluation_split=str(document["evaluation_split"]),
        test_access_allowed=False,
        primary_metric=str(document["primary_metric"]),
        primary_definition=str(document["primary_definition"]),
        metrics=tuple(str(m) for m in metrics_raw),
        maximum_development_date=max_dev,
        protected_starter_dir=str(document["protected_starter_dir"]),
        prediction_columns=tuple(str(c) for c in pred_cols_raw),
        raw=dict(document),
    )


def load_task_contract(
    repo: Path, relative_path: Path = DEFAULT_TASK_CONTRACT_PATH
) -> TaskContract:
    path = repo / relative_path
    if not path.is_file():
        raise CycleError(f"missing task contract: {path}")
    return validate_task_contract(load_json(path))


class TaskAdapter(ABC):
    """Adapter connecting a domain dataset/evaluator to BOB-Agent's governed runner."""

    adapter_id: str

    @abstractmethod
    def load_development_splits(self, data_dir: Path) -> dict[str, list[Any]]:
        """Load train and valid splits only; must reject held-out test rows."""

    @abstractmethod
    def evaluate_validation(
        self, valid_rows: Sequence[Any], scores: Sequence[float]
    ) -> dict[str, float]:
        """Score validation predictions against the protected task metric."""


class KuaiRandRankingAdapter(TaskAdapter):
    """Canonical KuaiRand-Pure within-user ranking adapter backed by starter/."""

    adapter_id = "kuairand_within_user_ranking"

    def load_development_splits(self, data_dir: Path) -> dict[str, list[Any]]:
        starter_data = importlib.import_module("starter.data")
        splits = starter_data.load(str(data_dir))
        if not isinstance(splits, dict) or "train" not in splits or "valid" not in splits:
            raise CycleError("starter.data.load must return train and valid splits")
        if splits.get("test"):
            raise CycleError("development dataset unexpectedly contained held-out test rows")
        return {"train": list(splits["train"]), "valid": list(splits["valid"])}

    def evaluate_validation(
        self, valid_rows: Sequence[Any], scores: Sequence[float]
    ) -> dict[str, float]:
        starter_evaluate = importlib.import_module("starter.evaluate")
        users = [row[1] for row in valid_rows]
        labels = [row[6] for row in valid_rows]
        raw = starter_evaluate.evaluate(users, labels, list(scores))
        return {
            key: float(val.item() if hasattr(val, "item") else val)
            for key, val in raw.items()
        }


class TabularBinaryAUCAdapter(TaskAdapter):
    """Reference generic adapter for binary tabular / risk / CTR tasks (pure Python AUC)."""

    adapter_id = "tabular_binary_auc"

    def load_development_splits(self, data_dir: Path) -> dict[str, list[Any]]:
        train_path = data_dir / "train.json"
        valid_path = data_dir / "valid.json"
        if not (train_path.is_file() and valid_path.is_file()):
            raise CycleError(
                "tabular_binary_auc expects train.json and valid.json in data_dir"
            )
        if (data_dir / "test.json").exists():
            raise CycleError("development directory must not expose held-out test.json")
        return {
            "train": list(load_json(train_path).get("rows", [])),
            "valid": list(load_json(valid_path).get("rows", [])),
        }

    def evaluate_validation(
        self, valid_rows: Sequence[Any], scores: Sequence[float]
    ) -> dict[str, float]:
        if len(valid_rows) != len(scores) or not scores:
            raise CycleError("valid_rows and scores must be aligned and non-empty")
        pairs = sorted(
            zip(
                [float(s) for s in scores],
                [int(row["label"] if isinstance(row, Mapping) else row[-1]) for row in valid_rows],
            ),
            key=lambda item: item[0],
        )
        n_pos = sum(label for _, label in pairs)
        n_neg = len(pairs) - n_pos
        if n_pos == 0 or n_neg == 0:
            raise CycleError("tabular_binary_auc requires both positive and negative labels")
        rank_sum = 0.0
        idx = 0
        while idx < len(pairs):
            end = idx
            while end + 1 < len(pairs) and pairs[end + 1][0] == pairs[idx][0]:
                end += 1
            avg_rank = 0.5 * (idx + end) + 1.0
            pos_in_tie = sum(pairs[k][1] for k in range(idx, end + 1))
            rank_sum += avg_rank * pos_in_tie
            idx = end + 1
        auc = (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        return {"AUC": float(auc), "primary": float(auc)}


_ADAPTERS: dict[str, TaskAdapter] = {}


def register_task_adapter(adapter: TaskAdapter) -> None:
    if not getattr(adapter, "adapter_id", "").strip():
        raise CycleError("task adapter must declare a non-empty adapter_id")
    _ADAPTERS[adapter.adapter_id] = adapter


def list_task_adapters() -> tuple[str, ...]:
    return tuple(sorted(_ADAPTERS))


def get_task_adapter(adapter_id: str) -> TaskAdapter:
    adapter = _ADAPTERS.get(adapter_id)
    if adapter is None:
        raise CycleError(
            f"unsupported task adapter {adapter_id!r}; registered: {list(list_task_adapters())}"
        )
    return adapter


register_task_adapter(KuaiRandRankingAdapter())
register_task_adapter(TabularBinaryAUCAdapter())
try:  # Optional vertical plugin (requires numpy)
    importlib.import_module("src.quant.adapter")
except ImportError:  # pragma: no cover - stdlib-only environment
    pass
