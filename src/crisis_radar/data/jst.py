"""Jorda-Schularick-Taylor Macrohistory Database (annual, 18 countries since 1870)."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd

from crisis_radar.data import http
from crisis_radar.data.base import FetchResult, fetch_one
from crisis_radar.store import RawStore

SOURCE = "jst"
SERIES_ID = "jst_panel"


def parse_xlsx(content: bytes) -> pd.DataFrame:
    """Read the JST workbook; adds a year-end ``observation_date``."""
    df = pd.read_excel(io.BytesIO(content), engine="calamine")
    if not {"year", "iso", "crisisJST"} <= set(df.columns):
        raise http.FetchError(f"unexpected JST columns {list(df.columns)[:6]}")
    dates = pd.PeriodIndex(df["year"].astype(int).astype(str), freq="Y").to_timestamp(how="end")
    df.insert(0, "observation_date", dates.normalize())
    return df.rename(columns={"country": "country_name", "iso": "country"})


def download(spec: dict[str, Any], get: http.Getter = http.get):
    page = spec["page"]
    url = http.find_link(get(page).decode("utf-8", "replace"), spec["file_pattern"], page)
    df = parse_xlsx(get(url))
    return df, {"url": url, "file": url.split("?")[0].rsplit("/", 1)[-1], "freq": "A"}


def fetch(
    spec: dict[str, Any], store: RawStore, get: http.Getter = http.get, refresh: bool = False
) -> list[FetchResult]:
    return [fetch_one(store, SOURCE, SERIES_ID, lambda: download(spec, get), refresh)]
