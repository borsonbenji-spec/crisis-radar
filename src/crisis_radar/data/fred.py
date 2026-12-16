"""FRED fetcher (keyless ``fredgraph.csv`` endpoint).

The CSV endpoint gives the latest revised values only. Historical vintages (ALFRED)
need ``FRED_API_KEY`` and are added in Phase 3.
"""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from crisis_radar.data import http
from crisis_radar.data.base import FetchResult, fetch_one
from crisis_radar.data.dates import to_period_end
from crisis_radar.store import RawStore

SOURCE = "fred"
CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def parse_csv(content: bytes, series_id: str, freq: str) -> pd.DataFrame:
    """Parse a fredgraph CSV into ``observation_date, value`` (missing '.' becomes NaN)."""
    df = pd.read_csv(io.BytesIO(content), na_values=["."])
    date_col = next((c for c in ("observation_date", "DATE") if c in df.columns), None)
    if date_col is None or series_id not in df.columns:
        raise http.FetchError(f"unexpected FRED CSV columns {list(df.columns)[:5]}")
    out = pd.DataFrame(
        {
            "observation_date": to_period_end(df[date_col], freq).to_numpy(),
            "value": pd.to_numeric(df[series_id], errors="coerce").to_numpy(),
        }
    )
    return out.dropna(subset=["value"]).reset_index(drop=True)


def download(series_id: str, spec: dict[str, Any], get: http.Getter = http.get):
    """Download one series; returns (frame, metadata)."""
    content = get(CSV_URL, params={"id": series_id})
    df = parse_csv(content, series_id, spec["freq"])
    return df, {"url": f"{CSV_URL}?id={series_id}", "freq": spec["freq"], "method": "fredgraph_csv"}


def fetch(
    specs: dict[str, dict[str, Any]],
    store: RawStore,
    get: http.Getter = http.get,
    refresh: bool = False,
    max_workers: int = 4,
) -> list[FetchResult]:
    """Fetch every configured FRED series (a few in parallel; each request is slow)."""

    def one(item: tuple[str, dict[str, Any]]) -> FetchResult:
        sid, spec = item
        return fetch_one(store, SOURCE, sid, lambda: download(sid, spec, get), refresh)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(one, specs.items()))
