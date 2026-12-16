"""Robert Shiller's monthly S&P data (price, dividends, earnings, CPI, CAPE since 1871)."""

from __future__ import annotations

import io
import re
from typing import Any

import pandas as pd

from crisis_radar.data import http
from crisis_radar.data.base import FetchResult, fetch_one
from crisis_radar.store import RawStore

SOURCE = "shiller"
SERIES_ID = "ie_data"

# Column positions in the "Data" sheet (stable for many years); names are ours.
_COLUMNS = {
    0: "date_code",
    1: "price",
    2: "dividend",
    3: "earnings",
    4: "cpi",
    6: "gs10",
    7: "real_price",
    8: "real_dividend",
    9: "real_tr_price",
    10: "real_earnings",
    11: "real_tr_earnings",
    12: "cape",
}
_EXPECTED_HEADERS = {1: "P", 2: "D", 3: "E", 4: "CPI", 12: "CAPE"}


def parse_date_code(code: float | str) -> pd.Timestamp:
    """Shiller dates are 'YYYY.MM' decimals: 1871.1 means October, not January."""
    year, month = f"{float(code):.2f}".split(".")
    return pd.Period(f"{year}-{month}", freq="M").to_timestamp(how="end").normalize()


def parse_xls(content: bytes) -> pd.DataFrame:
    """Parse the 'Data' sheet into one row per month."""
    raw = pd.read_excel(io.BytesIO(content), sheet_name="Data", header=None, engine="calamine")
    header_row = raw.index[raw[0].astype(str).str.strip() == "Date"]
    if len(header_row) == 0:
        raise http.FetchError("could not find the 'Date' header row in Shiller data")
    hdr = raw.loc[header_row[0]]
    for pos, name in _EXPECTED_HEADERS.items():
        if str(hdr[pos]).strip() != name:
            raise http.FetchError(f"Shiller column {pos} is {hdr[pos]!r}, expected {name!r}")
    body = raw.loc[header_row[0] + 1 :, list(_COLUMNS)].rename(columns=_COLUMNS)
    body = body[body["date_code"].astype(str).str.fullmatch(r"\d{4}\.\d+")]
    df = body.apply(pd.to_numeric, errors="coerce")
    df.insert(0, "observation_date", [parse_date_code(c) for c in body["date_code"]])
    # Footnotes on provisional values ("Dec price is Dec 3rd close", "CPI estimated").
    tail = raw.loc[header_row[0] + 1 :].drop(index=body.index).stack().dropna().map(str)
    df.attrs["notes"] = [n.strip() for n in tail if re.search(r"[A-Za-z]{3}", n)]
    return df.drop(columns="date_code").reset_index(drop=True)


def download(spec: dict[str, Any], get: http.Getter = http.get):
    page = spec["page"]
    url = http.find_link(get(page).decode("utf-8", "replace"), spec["file_pattern"], page)
    df = parse_xls(get(url))
    # Shiller's latest rows are provisional (e.g. "Dec price is Dec 3rd close").
    return df, {"url": url, "freq": "M", "notes": df.attrs.get("notes", [])}


def fetch(
    spec: dict[str, Any], store: RawStore, get: http.Getter = http.get, refresh: bool = False
) -> list[FetchResult]:
    return [fetch_one(store, SOURCE, SERIES_ID, lambda: download(spec, get), refresh)]
