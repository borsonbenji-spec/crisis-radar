"""OECD Composite Leading Indicators via the OECD SDMX REST API (CSV format)."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd

from crisis_radar.data import http
from crisis_radar.data.base import FetchResult, fetch_one
from crisis_radar.data.dates import parse_period_strings
from crisis_radar.store import RawStore

SOURCE = "oecd"
BASE = "https://sdmx.oecd.org/public/rest/data/{dataflow},/{key}"


def cli_key(countries: list[str], measure: str = "LI") -> str:
    """SDMX key: REF_AREA.FREQ.MEASURE.UNIT.ACTIVITY.ADJUSTMENT.TRANSFORMATION.HORIZON.METHOD."""
    return f"{'+'.join(countries)}.M.{measure}...AA...H"


def parse_csv(content: bytes) -> pd.DataFrame:
    """Parse an SDMX ``csvfile`` into ``country, observation_date, value`` plus dimensions."""
    df = pd.read_csv(io.BytesIO(content))
    if not {"REF_AREA", "TIME_PERIOD", "OBS_VALUE"} <= set(df.columns):
        raise http.FetchError(f"unexpected OECD columns {list(df.columns)[:6]}")
    out = pd.DataFrame(
        {
            "country": df["REF_AREA"],
            "observation_date": parse_period_strings(df["TIME_PERIOD"]),
            "value": pd.to_numeric(df["OBS_VALUE"], errors="coerce"),
            "measure": df["MEASURE"],
            "adjustment": df["ADJUSTMENT"],
            "obs_status": df.get("OBS_STATUS"),
        }
    )
    return (
        out.dropna(subset=["value"])
        .sort_values(["country", "observation_date"])
        .reset_index(drop=True)
    )


def download(spec: dict[str, Any], countries: list[str], get: http.Getter = http.get):
    url = BASE.format(dataflow=spec["dataflow"], key=cli_key(countries, spec["measure"]))
    df = parse_csv(get(url, params={"format": "csvfile"}))
    missing = sorted(set(countries) - set(df["country"]))
    return df, {"url": url, "freq": spec["freq"], "countries_missing": missing}


def fetch(
    specs: dict[str, dict[str, Any]],
    countries: list[str],
    store: RawStore,
    get: http.Getter = http.get,
    refresh: bool = False,
) -> list[FetchResult]:
    """Fetch each configured OECD dataset (currently the CLI)."""
    return [
        fetch_one(store, SOURCE, name, lambda s=spec: download(s, countries, get), refresh)
        for name, spec in specs.items()
    ]
