"""Time-safe OHLCV market panel loader, Walk-Forward splitter, and synthetic market generator."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np


DEFAULT_ETF_UNIVERSE: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "DIA",
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE",
    "TLT", "IEF", "SHY", "LQD", "HYG",
    "GLD", "SLV", "USO",
    "EFA", "EEM", "VNQ",
)


@dataclass(frozen=True)
class MarketPanel:
    """Aligned (T, N) daily OHLCV panel bound to a deterministic SHA-256 data hash."""

    dates: tuple[str, ...]
    symbols: tuple[str, ...]
    close: np.ndarray      # adjusted close (T, N), float64
    open_: np.ndarray      # open (T, N), float64
    high: np.ndarray       # high (T, N), float64
    low: np.ndarray        # low (T, N), float64
    volume: np.ndarray     # volume (T, N), float64
    data_hash: str
    max_date_enforced: str | None = None

    @property
    def n_days(self) -> int:
        return len(self.dates)

    @property
    def n_assets(self) -> int:
        return len(self.symbols)

    def copy_with_arrays(
        self,
        *,
        close: np.ndarray,
        open_: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        volume: np.ndarray,
    ) -> "MarketPanel":
        return MarketPanel(
            dates=self.dates,
            symbols=self.symbols,
            close=close,
            open_=open_,
            high=high,
            low=low,
            volume=volume,
            data_hash=self.data_hash,
            max_date_enforced=self.max_date_enforced,
        )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_market_panel(
    data_dir: Path,
    *,
    symbols: Sequence[str] | None = None,
    max_date: str | None = "2024-06-30",
    allow_test: bool = False,
) -> MarketPanel:
    """Load aligned per-symbol CSVs with strict fail-closed temporal truncation.

    Unless ``allow_test=True``, all rows with ``date > max_date`` are strictly excluded
    before constructing arrays so held-out test bars never enter development memory.
    """
    data_dir = data_dir.resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"quant data directory not found: {data_dir}")

    manifest_path = data_dir / "dataset_manifest.json"
    expected_hashes: dict[str, str] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for fname, info in (manifest.get("files") or {}).items():
            if isinstance(info, dict) and isinstance(info.get("sha256"), str):
                expected_hashes[str(fname)] = info["sha256"].lower()

    if symbols is None:
        csv_paths = sorted(data_dir.glob("*.csv"))
        selected_symbols = [p.stem.upper() for p in csv_paths]
    else:
        selected_symbols = [str(s).upper() for s in symbols]
        csv_paths = [data_dir / f"{sym}.csv" for sym in selected_symbols]

    if len(csv_paths) < 4:
        raise ValueError(f"need at least 4 asset CSVs for cross-sectional alpha, found {len(csv_paths)}")

    effective_max = None if allow_test else max_date
    per_symbol_rows: dict[str, dict[str, tuple[float, float, float, float, float]]] = {}
    file_hashes: list[tuple[str, str]] = []

    for sym, path in zip(selected_symbols, csv_paths):
        if not path.is_file():
            raise FileNotFoundError(f"missing symbol CSV: {path}")
        actual_hash = _sha256_file(path)
        expected = expected_hashes.get(path.name)
        if expected is not None and actual_hash != expected:
            raise ValueError(
                f"dataset manifest SHA-256 mismatch for {path.name}: "
                f"expected {expected}, got {actual_hash}"
            )
        file_hashes.append((path.name, actual_hash))

        rows_by_date: dict[str, tuple[float, float, float, float, float]] = {}
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                dt = str(row.get("date", "")).strip()
                if not dt:
                    continue
                if effective_max is not None and dt > effective_max:
                    continue
                try:
                    adj_close = float(row.get("adj_close") or row["close"])
                    raw_close = float(row["close"])
                    scale = (adj_close / raw_close) if raw_close > 0 else 1.0
                    open_v = float(row.get("open") or raw_close) * scale
                    high_v = float(row.get("high") or raw_close) * scale
                    low_v = float(row.get("low") or raw_close) * scale
                    vol_v = max(0.0, float(row.get("volume") or 0.0))
                except (KeyError, TypeError, ValueError):
                    continue
                if not (np.isfinite(adj_close) and adj_close > 0.0):
                    continue
                rows_by_date[dt] = (adj_close, open_v, high_v, low_v, vol_v)
        if not rows_by_date:
            raise ValueError(f"symbol {sym} has no valid rows up to {effective_max}")
        per_symbol_rows[sym] = rows_by_date

    common_dates = sorted(set.intersection(*(set(m.keys()) for m in per_symbol_rows.values())))
    if len(common_dates) < 120:
        raise ValueError(
            f"insufficient aligned common trading dates ({len(common_dates)} < 120)"
        )

    n_days = len(common_dates)
    n_assets = len(selected_symbols)
    close = np.empty((n_days, n_assets), dtype=np.float64)
    open_ = np.empty((n_days, n_assets), dtype=np.float64)
    high = np.empty((n_days, n_assets), dtype=np.float64)
    low = np.empty((n_days, n_assets), dtype=np.float64)
    volume = np.empty((n_days, n_assets), dtype=np.float64)

    for j, sym in enumerate(selected_symbols):
        mapping = per_symbol_rows[sym]
        for i, dt in enumerate(common_dates):
            c, o, h, l, v = mapping[dt]
            close[i, j] = c
            open_[i, j] = o
            high[i, j] = h
            low[i, j] = l
            volume[i, j] = v

    canonical_hash_input = json.dumps(
        {
            "symbols": selected_symbols,
            "max_date": effective_max,
            "first_date": common_dates[0],
            "last_date": common_dates[-1],
            "n_days": n_days,
            "file_hashes": file_hashes,
        },
        sort_keys=True,
    ).encode("utf-8")

    return MarketPanel(
        dates=tuple(common_dates),
        symbols=tuple(selected_symbols),
        close=close,
        open_=open_,
        high=high,
        low=low,
        volume=volume,
        data_hash=_sha256_bytes(canonical_hash_input),
        max_date_enforced=effective_max,
    )


def generate_synthetic_market_panel(
    *,
    n_days: int = 1260,
    n_assets: int = 16,
    seed: int = 42,
    start_date: str = "2019-01-02",
) -> MarketPanel:
    """Generate a realistic multi-regime synthetic OHLCV market panel for offline tests/CI.

    Includes persistent cross-sectional momentum, volatility clustering, and volume
    dynamics so causal factors produce meaningful non-degenerate IC and Sharpe signals.
    """
    rng = np.random.default_rng(seed)
    start = date.fromisoformat(start_date)
    dates: list[str] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += timedelta(days=1)

    symbols = tuple(f"ETF{idx:02d}" for idx in range(1, n_assets + 1))

    # Latent persistent asset-specific alpha drift (AR(1) process with slow regime shifts)
    latent_drift = np.zeros((n_days, n_assets), dtype=np.float64)
    market_vol = np.full(n_days, 0.011, dtype=np.float64)
    asset_beta = rng.uniform(0.6, 1.4, size=n_assets)
    asset_idio_vol = rng.uniform(0.006, 0.016, size=n_assets)

    for t in range(1, n_days):
        market_vol[t] = 0.94 * market_vol[t - 1] + 0.06 * (0.010 + abs(rng.normal(0, 0.006)))
        latent_drift[t] = 0.965 * latent_drift[t - 1] + rng.normal(0.0, 0.00055, size=n_assets)

    market_ret = rng.normal(0.00035, market_vol)
    idio_ret = rng.normal(0.0, asset_idio_vol[None, :], size=(n_days, n_assets))
    daily_ret = market_ret[:, None] * asset_beta[None, :] + latent_drift + idio_ret
    daily_ret = np.clip(daily_ret, -0.15, 0.15)

    close = np.empty((n_days, n_assets), dtype=np.float64)
    close[0] = rng.uniform(40.0, 220.0, size=n_assets)
    for t in range(1, n_days):
        close[t] = close[t - 1] * (1.0 + daily_ret[t])

    intraday_span = np.abs(rng.normal(0.004, 0.003, size=(n_days, n_assets)))
    open_ = close / (1.0 + np.clip(rng.normal(0.0, 0.002, size=(n_days, n_assets)), -0.02, 0.02))
    high = np.maximum(open_, close) * (1.0 + intraday_span)
    low = np.minimum(open_, close) * np.maximum(0.5, 1.0 - intraday_span)
    base_vol = rng.uniform(5e5, 8e6, size=n_assets)
    volume = base_vol[None, :] * np.exp(
        rng.normal(0.0, 0.25, size=(n_days, n_assets)) + 15.0 * np.abs(daily_ret)
    )

    digest = _sha256_bytes(
        json.dumps(
            {
                "synthetic": True,
                "seed": seed,
                "n_days": n_days,
                "n_assets": n_assets,
                "first_date": dates[0],
                "last_date": dates[-1],
            },
            sort_keys=True,
        ).encode("utf-8")
    )

    return MarketPanel(
        dates=tuple(dates),
        symbols=symbols,
        close=close,
        open_=open_,
        high=high,
        low=low,
        volume=volume,
        data_hash=digest,
        max_date_enforced=dates[-1],
    )


def walk_forward_fold_slices(
    dates: Sequence[str],
    *,
    valid_start: str,
    valid_end: str,
    n_folds: int = 3,
) -> list[dict[str, Any]]:
    """Split [valid_start, valid_end] into contiguous Walk-Forward OOS folds."""
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    valid_indices = [
        idx for idx, dt in enumerate(dates) if valid_start <= dt <= valid_end
    ]
    if len(valid_indices) < n_folds * 15:
        raise ValueError(
            f"insufficient validation trading days ({len(valid_indices)}) for {n_folds} folds"
        )
    start_idx = valid_indices[0]
    if start_idx < 80:
        raise ValueError(
            f"insufficient pre-validation training history ({start_idx} days < 80)"
        )

    chunks = np.array_split(np.asarray(valid_indices, dtype=np.int64), n_folds)
    folds: list[dict[str, Any]] = []
    for fold_num, chunk in enumerate(chunks, start=1):
        eval_start = int(chunk[0])
        eval_end = int(chunk[-1])
        train_end = eval_start - 1
        folds.append(
            {
                "fold": fold_num,
                "train_start_idx": 0,
                "train_end_idx": train_end,
                "train_start_date": dates[0],
                "train_end_date": dates[train_end],
                "eval_start_idx": eval_start,
                "eval_end_idx": eval_end,
                "eval_start_date": dates[eval_start],
                "eval_end_date": dates[eval_end],
                "eval_days": eval_end - eval_start + 1,
            }
        )
    return folds
