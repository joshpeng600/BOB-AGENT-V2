#!/usr/bin/env python3
"""Download free public daily adjusted OHLCV CSVs for BOB-Quant's 25-ETF universe.

Uses Yahoo Finance's public chart JSON endpoint (no API key required, pure Python stdlib).
Stores CSVs under gitignored ``data/quant/`` along with a SHA-256 ``dataset_manifest.json``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.quant.data import DEFAULT_ETF_UNIVERSE


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _date_to_epoch(iso_date: str) -> int:
    dt = datetime.strptime(iso_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def fetch_symbol_ohlcv(
    symbol: str,
    *,
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
    timeout: int = 15,
) -> list[tuple[str, float, float, float, float, float, float]]:
    """Fetch daily OHLCV + adjusted close rows for one ticker."""
    p1 = _date_to_epoch(start_date)
    p2 = _date_to_epoch(end_date) + 86400
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={p1}&period2={p2}&interval=1d&events=div,splits"
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; BOB-Quant/2.0)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    result = (payload.get("chart") or {}).get("result")
    if not result:
        raise RuntimeError(f"no chart data returned for {symbol}")
    item = result[0]
    timestamps = item.get("timestamp") or []
    quote = (item.get("indicators", {}).get("quote") or [{}])[0]
    adj_list = (item.get("indicators", {}).get("adjclose") or [{}])[0].get("adjclose") or []
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    rows: list[tuple[str, float, float, float, float, float, float]] = []
    seen_dates: set[str] = set()
    for idx, ts in enumerate(timestamps):
        o = opens[idx] if idx < len(opens) else None
        h = highs[idx] if idx < len(highs) else None
        l = lows[idx] if idx < len(lows) else None
        c = closes[idx] if idx < len(closes) else None
        adj = adj_list[idx] if idx < len(adj_list) else c
        v = volumes[idx] if idx < len(volumes) else 0.0
        if any(val is None for val in (o, h, l, c, adj)):
            continue
        if float(c) <= 0.0 or float(adj) <= 0.0:
            continue
        iso = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
        if iso in seen_dates or iso < start_date or iso > end_date:
            continue
        seen_dates.add(iso)
        rows.append(
            (
                iso,
                float(o),
                float(h),
                float(l),
                float(c),
                float(adj),
                float(v or 0.0),
            )
        )
    rows.sort(key=lambda r: r[0])
    return rows


def download_universe(
    output_dir: Path,
    *,
    symbols: Sequence[str] = DEFAULT_ETF_UNIVERSE,
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
    sleep_seconds: float = 0.15,
) -> dict[str, object]:
    """Download all requested ETF CSVs and write a SHA-256 dataset_manifest.json."""
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, object]] = {}
    succeeded: list[str] = []
    failed: list[dict[str, str]] = []

    for sym in symbols:
        sym = sym.upper().strip()
        try:
            rows = fetch_symbol_ohlcv(sym, start_date=start_date, end_date=end_date)
            if len(rows) < 250:
                raise RuntimeError(f"too few rows ({len(rows)}) for {sym}")
            csv_path = output_dir / f"{sym}.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["date", "open", "high", "low", "close", "adj_close", "volume"])
                for r in rows:
                    writer.writerow(
                        [
                            r[0],
                            f"{r[1]:.6f}",
                            f"{r[2]:.6f}",
                            f"{r[3]:.6f}",
                            f"{r[4]:.6f}",
                            f"{r[5]:.6f}",
                            f"{r[6]:.1f}",
                        ]
                    )
            files_meta[csv_path.name] = {
                "symbol": sym,
                "rows": len(rows),
                "first_date": rows[0][0],
                "last_date": rows[-1][0],
                "sha256": _sha256_file(csv_path),
            }
            succeeded.append(sym)
        except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError) as exc:
            failed.append({"symbol": sym, "error": str(exc)})
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    manifest = {
        "schema_version": 1,
        "source": "yahoo_finance_public_chart_v8",
        "start_date": start_date,
        "end_date": end_date,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "symbol_count": len(succeeded),
        "symbols": succeeded,
        "failed": failed,
        "files": files_meta,
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch real public US ETF daily OHLCV data for BOB-Quant.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/quant"))
    parser.add_argument("--start-date", default="2018-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--symbols", help="comma-separated ticker override (default: 25 liquid US ETFs)")
    args = parser.parse_args(argv)

    symbols = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        if args.symbols
        else list(DEFAULT_ETF_UNIVERSE)
    )
    manifest = download_universe(
        args.output_dir,
        symbols=symbols,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    print(
        f"DOWNLOADED_SYMBOLS={manifest['symbol_count']}/{len(symbols)} "
        f"OUTPUT_DIR={args.output_dir.resolve()}"
    )
    if manifest["failed"]:
        print(f"FAILED={manifest['failed']}", file=sys.stderr)
    return 0 if int(manifest["symbol_count"]) >= 10 else 1


if __name__ == "__main__":
    raise SystemExit(main())
