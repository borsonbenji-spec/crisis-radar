"""Shared fetch bookkeeping: caching, error capture and result records."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from crisis_radar.store import RawStore


@dataclass(frozen=True)
class FetchResult:
    """Outcome of fetching one series: ``ok``, ``cached`` or ``failed``."""

    source: str
    series_id: str
    status: str
    rows: int = 0
    error: str = ""


def fetch_one(
    store: RawStore,
    source: str,
    series_id: str,
    download: Callable[[], tuple[pd.DataFrame, dict[str, Any]]],
    refresh: bool = False,
) -> FetchResult:
    """Download and cache one series unless cached; never raises (failures are recorded)."""
    if not refresh and store.exists(source, series_id):
        return FetchResult(
            source, series_id, "cached", store.meta(source, series_id).get("rows", 0)
        )
    try:
        df, meta = download()
        if df.empty:
            raise ValueError("download returned no rows")
        store.write(df, source, series_id, **meta)
        return FetchResult(source, series_id, "ok", len(df))
    except Exception as exc:  # noqa: BLE001 - recorded and reported, never swallowed silently
        return FetchResult(source, series_id, "failed", error=f"{type(exc).__name__}: {exc}")
