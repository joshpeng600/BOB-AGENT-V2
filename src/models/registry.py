"""Plugin model registry so role D can add model families without hardcoding the runner."""
from __future__ import annotations

from typing import Any, Callable

from src.models.fm import FactorizationMachine
from src.models.nfm import NeuralFactorizationMachine
from src.models.plugins import (
    LightGBMRankingModel,
    PyTorchDeepFM,
    optional_plugins_status,
)

ModelFactory = Callable[..., Any]

_REGISTRY: dict[str, ModelFactory] = {}


def register_model(name: str, factory: ModelFactory) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("model name must be a non-empty string")
    _REGISTRY[name] = factory


def list_models() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def build_model(name: str, *, feature_dim: int, **kwargs: Any) -> Any:
    factory = _REGISTRY.get(name)
    if factory is None:
        raise ValueError(
            f"unsupported model {name!r}; registered models: {list(list_models())}"
        )
    return factory(feature_dim=feature_dim, **kwargs)


def _build_fm(*, feature_dim: int, **kwargs: Any) -> FactorizationMachine:
    return FactorizationMachine(
        feature_dim=feature_dim,
        embedding_dim=int(kwargs.get("embedding_dim", 16)),
        learning_rate=float(kwargs.get("learning_rate", 0.001)),
        l2=float(kwargs.get("l2", 1e-6)),
        seed=int(kwargs.get("seed", 0)),
        optimizer_mode=str(kwargs.get("optimizer_mode", "dense")),
    )


def _build_nfm(*, feature_dim: int, **kwargs: Any) -> NeuralFactorizationMachine:
    return NeuralFactorizationMachine(
        feature_dim=feature_dim,
        embedding_dim=int(kwargs.get("embedding_dim", 16)),
        hidden_dim=int(kwargs.get("hidden_dim", 16)),
        learning_rate=float(kwargs.get("learning_rate", 0.001)),
        l2=float(kwargs.get("l2", 1e-6)),
        seed=int(kwargs.get("seed", 0)),
    )


def _build_lightgbm(*, feature_dim: int, **kwargs: Any) -> LightGBMRankingModel:
    return LightGBMRankingModel(
        feature_dim=feature_dim,
        learning_rate=float(kwargs.get("learning_rate", 0.05)),
        l2=float(kwargs.get("l2", 1.0)),
        num_leaves=int(kwargs.get("num_leaves", 31)),
        n_estimators=int(kwargs.get("n_estimators", 200)),
        objective=str(kwargs.get("lgb_objective", "lambdarank")),
        seed=int(kwargs.get("seed", 0)),
    )


def _build_torch_deepfm(*, feature_dim: int, **kwargs: Any) -> PyTorchDeepFM:
    return PyTorchDeepFM(
        feature_dim=feature_dim,
        embedding_dim=int(kwargs.get("embedding_dim", 16)),
        hidden_dim=int(kwargs.get("hidden_dim", 32)),
        learning_rate=float(kwargs.get("learning_rate", 0.001)),
        l2=float(kwargs.get("l2", 1e-6)),
        seed=int(kwargs.get("seed", 0)),
    )


register_model("factorization_machine", _build_fm)
register_model("neural_fm", _build_nfm)
register_model("lightgbm_ranker", _build_lightgbm)
register_model("torch_deepfm", _build_torch_deepfm)

__all__ = ["build_model", "list_models", "optional_plugins_status", "register_model"]
