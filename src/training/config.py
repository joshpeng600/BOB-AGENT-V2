"""Validated, resolved training configuration."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


from src.training.schedule import VALID_LR_SCHEDULES


@dataclass(frozen=True)
class ResolvedTrainingConfig:
    seed: int = 0
    batch_size: int = 8192
    epochs: int = 40
    patience: int = 4
    max_batches: int | None = None
    lr_schedule: str = "constant"
    min_lr_ratio: float = 0.1

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.epochs < 1 or self.patience < 1:
            raise ValueError("batch_size, epochs, and patience must be positive")
        if self.max_batches is not None and self.max_batches < 1:
            raise ValueError("max_batches must be positive when provided")
        if self.lr_schedule not in VALID_LR_SCHEDULES:
            raise ValueError(
                f"lr_schedule must be one of {VALID_LR_SCHEDULES}, got {self.lr_schedule!r}"
            )
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be between 0.0 and 1.0")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "ResolvedTrainingConfig":
        known = {
            "seed",
            "batch_size",
            "batch",
            "epochs",
            "epoch",
            "patience",
            "max_batches",
            "lr_schedule",
            "min_lr_ratio",
        }
        unknown = set(values).difference(known)
        if unknown:
            raise ValueError(f"unknown training config fields: {sorted(unknown)}")
        return cls(
            seed=int(values.get("seed", 0)),
            batch_size=int(values.get("batch_size", values.get("batch", 8192))),
            epochs=int(values.get("epochs", values.get("epoch", 40))),
            patience=int(values.get("patience", 4)),
            max_batches=(
                None if values.get("max_batches") is None else int(values["max_batches"])
            ),
            lr_schedule=str(values.get("lr_schedule", "constant")),
            min_lr_ratio=float(values.get("min_lr_ratio", 0.1)),
        )

    def as_dict(self) -> dict[str, int | None]:
        return asdict(self)
