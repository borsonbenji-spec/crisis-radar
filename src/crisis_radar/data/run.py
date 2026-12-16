"""Run all fetchers from ``config/sources.yaml`` and write a fetch manifest."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from crisis_radar.data import bis, fred, jst, markets, oecd, shiller, worldbank
from crisis_radar.data.base import FetchResult
from crisis_radar.store import RawStore

SOURCES = ("fred", "yfinance", "worldbank", "oecd", "bis", "jst", "shiller")


def run(
    cfg: dict[str, Any], store: RawStore, sources: Iterable[str] = SOURCES, refresh: bool = False
) -> list[FetchResult]:
    """Fetch the requested sources; failures are returned, not raised."""
    countries = cfg["countries"]
    jobs = {
        "fred": lambda: fred.fetch(cfg["fred"], store, refresh=refresh),
        "yfinance": lambda: markets.fetch(cfg["yfinance"], store, refresh=refresh),
        "worldbank": lambda: worldbank.fetch(cfg["worldbank"], countries, store, refresh=refresh),
        "oecd": lambda: oecd.fetch(cfg["oecd"], countries, store, refresh=refresh),
        "bis": lambda: bis.fetch(cfg["bis"], store, refresh=refresh),
        "jst": lambda: jst.fetch(cfg["jst"], store, refresh=refresh),
        "shiller": lambda: shiller.fetch(cfg["shiller"], store, refresh=refresh),
    }
    unknown = set(sources) - set(jobs)
    if unknown:
        raise ValueError(f"unknown sources: {sorted(unknown)}")
    results: list[FetchResult] = []
    for name in sources:
        results.extend(jobs[name]())
    write_manifest(store, results)
    return results


def write_manifest(store: RawStore, results: list[FetchResult]) -> None:
    """Record this run's per-series outcome in ``data/raw/_manifest.json``."""
    store.root.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "results": [asdict(r) for r in results],
    }
    (store.root / "_manifest.json").write_text(json.dumps(payload, indent=2))


def coverage(store: RawStore, countries: list[str]) -> dict[str, Any]:
    """Cached file count, and which configured countries appear in each panel file."""
    by_file: dict[str, list[str]] = {}
    for p in sorted(store.root.glob("*/*.parquet")):
        if "country" in pq.read_schema(p).names:
            present = set(pd.read_parquet(p, columns=["country"])["country"].dropna())
            by_file[f"{p.parent.name}/{p.stem}"] = sorted(present & set(countries))
    covered = sorted(set().union(*by_file.values())) if by_file else []
    return {"files": len(store.catalog()), "countries": covered, "by_file": by_file}
