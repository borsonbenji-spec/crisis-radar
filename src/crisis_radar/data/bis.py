"""BIS statistics from the bulk "flat CSV" downloads on data.bis.org.

Columns arrive as ``CODE:Label`` and values as ``code: label``; both are reduced to
the code so the panel is easy to filter. All countries are kept (global spillovers).
"""

from __future__ import annotations

import io
import zipfile
from typing import Any

import pandas as pd

from crisis_radar.data import http
from crisis_radar.data.base import FetchResult, fetch_one
from crisis_radar.data.dates import parse_period_strings
from crisis_radar.store import RawStore

SOURCE = "bis"
BULK_URL = "https://data.bis.org/static/bulk/{dataset}_csv_flat.zip"
_DROP = {"STRUCTURE", "STRUCTURE_ID", "ACTION"}


def parse_zip(content: bytes) -> pd.DataFrame:
    """Read the single CSV inside a BIS bulk zip into a tidy frame."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise http.FetchError("BIS bulk download is not a zip file") from exc
    names = [n for n in zf.namelist() if n.endswith(".csv")]
    if len(names) != 1:
        raise http.FetchError(f"expected one CSV in BIS zip, found {names}")
    df = pd.read_csv(zf.open(names[0]), dtype=str, low_memory=False)
    df.columns = [c.split(":", 1)[0] for c in df.columns]
    if not {"TIME_PERIOD", "OBS_VALUE"} <= set(df.columns):
        raise http.FetchError(f"unexpected BIS columns {list(df.columns)[:8]}")
    df = df.drop(columns=[c for c in _DROP if c in df.columns])
    for col in df.columns.difference(["TIME_PERIOD", "OBS_VALUE", "TITLE_TS"]):
        if df[col].notna().any():  # some columns are entirely empty in a dataset
            df[col] = df[col].str.split(":", n=1).str[0].str.strip()
    df.insert(0, "observation_date", parse_period_strings(df.pop("TIME_PERIOD")))
    df.insert(1, "value", pd.to_numeric(df.pop("OBS_VALUE"), errors="coerce"))
    return df.dropna(subset=["observation_date", "value"]).reset_index(drop=True)


def download(dataset: str, get: http.Getter = http.get):
    url = BULK_URL.format(dataset=dataset)
    return parse_zip(get(url)), {"url": url, "dataset": dataset}


def fetch(
    specs: dict[str, dict[str, Any]],
    store: RawStore,
    get: http.Getter = http.get,
    refresh: bool = False,
) -> list[FetchResult]:
    """Fetch every configured BIS dataset."""
    return [fetch_one(store, SOURCE, ds, lambda ds=ds: download(ds, get), refresh) for ds in specs]
