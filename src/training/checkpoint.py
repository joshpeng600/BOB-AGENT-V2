"""Portable NumPy checkpoint format with JSON metadata and no pickle."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.models import build_model


FORMAT_VERSION = 2


def save_checkpoint(
    path: str | Path,
    model: Any,
    *,
    config: dict[str, Any],
    epoch: int,
    best_metric: float | None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format_version": FORMAT_VERSION,
        "model_name": model.checkpoint_model_name,
        "model_params": {
            **model.checkpoint_params, "learning_rate": model.learning_rate, "l2": model.l2,
        },
        "config": config,
        "epoch": int(epoch),
        "best_metric": best_metric,
    }
    np.savez_compressed(
        destination,
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
        **model.state_dict(),
    )


def load_checkpoint(path: str | Path) -> tuple[Any, dict[str, Any]]:
    with np.load(Path(path), allow_pickle=False) as payload:
        metadata = json.loads(str(payload["metadata"].item()))
        version = metadata.get("format_version")
        if version == FORMAT_VERSION:
            name = metadata["model_name"]
            params = metadata["model_params"]
        elif version == 1 and metadata.get("model_class") == "FactorizationMachine":
            # V1 also stamped NFM checkpoints as FM. The MLP state identifies them.
            params = {k: metadata[k] for k in ("feature_dim", "embedding_dim", "learning_rate", "l2")}
            if "H1" in payload.files:
                name = "neural_fm"
                params["hidden_dim"] = payload["H1"].shape[1]
            else:
                name = "factorization_machine"
                params["optimizer_mode"] = "sparse" if "step_count" in payload.files else "dense"
        else:
            raise ValueError("unsupported checkpoint format or model class")
        model = build_model(name, **params)
        model.load_state_dict({name: payload[name] for name in payload.files if name != "metadata"})
    return model, metadata
