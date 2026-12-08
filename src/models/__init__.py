"""Model contracts, implementations, optional plugins, and registry owned by Track 2 role D."""

from .base import RankingModel
from .fm import FactorizationMachine
from .nfm import NeuralFactorizationMachine
from .plugins import LightGBMRankingModel, PyTorchDeepFM, optional_plugins_status
from .registry import build_model, list_models, register_model

__all__ = [
    "FactorizationMachine",
    "LightGBMRankingModel",
    "NeuralFactorizationMachine",
    "PyTorchDeepFM",
    "RankingModel",
    "build_model",
    "list_models",
    "optional_plugins_status",
    "register_model",
]
