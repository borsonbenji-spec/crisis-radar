"""World Bank WDI fetcher using the per-indicator bulk CSV download (all countries).

As of 2026-12 the JSON API (behind Cloudflare) fails with 502 for most requests that are
not already cached (multi-country, ``per_page=1000``, ``page=``, or simply a different
country), so the bulk ``downloadformat=csv`` zip is used instead: one request per
indicator, every country and year. The file's "Last Updated Date" is kept in metadata.
"""

from __future__ import annotations

import io
import re
import zipfile
from typing import Any

import pandas as pd

from crisis_radar.data import http
from crisis_radar.data.base import FetchResult, fetch_one
from crisis_radar.data.dates import parse_period_strings
from crisis_radar.store import RawStore

SOURCE = "worldbank"
BULK_URL = "https://api.worldbank.org/v2/en/indicator/{indicator}"


def parse_bulk_zip(content: bytes, indicator: str) -> tuple[pd.DataFrame, str | None]:
    """Bulk zip -> long ``country, observation_date, value`` panel and the last-updated date."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise http.FetchError("World Bank bulk download is not a zip (firewall page?)") from exc
    names = [n for n in zf.namelist() if n.startswith(f"API_{indicator}_")]
    if len(names) != 1:
        raise http.FetchError(f"expected one API_{indicator}_*.csv in zip, found {zf.namelist()}")
    text = zf.read(names[0]).decode("utf-8-sig")
    updated = re.search(r'"Last Updated Date","([^"]+)"', text)
    header_at = text.find('"Country Name"')
    if header_at < 0:
        raise http.FetchError("no 'Country Name' header in World Bank CSV")
    wide = pd.read_csv(io.StringIO(text[header_at:]))
    if wide["Indicator Code"].nunique() != 1 or wide["Indicator Code"].iloc[0] != indicator:
        raise http.FetchError(f"World Bank CSV is not for {indicator}")
    years = [c for c in wide.columns if re.fullmatch(r"\d{4}", str(c))]
    long = wide.melt(
        id_vars=["Country Code"], value_vars=years, var_name="year", value_name="value"
    )
    df = pd.DataFrame(
        {
            "country": long["Country Code"],
            "observation_date": parse_period_strings(long["year"]),
            "value": pd.to_numeric(long["value"], errors="coerce"),
        }
    ).dropna(subset=["value"])
    df = df.sort_values(["country", "observation_date"]).reset_index(drop=True)
    return df, updated.group(1) if updated else None


def download(indicator: str, countries: list[str], get: http.Getter = http.get):
    """Download one indicator (all countries); returns (panel, metadata)."""
    url = BULK_URL.format(indicator=indicator)
    df, updated = parse_bulk_zip(get(url, params={"downloadformat": "csv"}), indicator)
    missing = sorted(set(countries) - set(df["country"]))
    return df, {
        "url": f"{url}?downloadformat=csv",
        "freq": "A",
        "source_last_updated": updated,
        "countries_missing": missing,
    }


def fetch(
    specs: dict[str, dict[str, Any]],
    countries: list[str],
    store: RawStore,
    get: http.Getter = http.get,
    refresh: bool = False,
) -> list[FetchResult]:
    """Fetch every configured indicator."""
    return [
        fetch_one(store, SOURCE, ind, lambda ind=ind: download(ind, countries, get), refresh)
        for ind in specs
    ]
