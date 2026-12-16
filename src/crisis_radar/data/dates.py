"""Date normalisation: periods become timezone-naive period-end timestamps."""

from __future__ import annotations

import pandas as pd

_PERIOD_FREQ = {"M": "M", "Q": "Q", "A": "Y", "Y": "Y"}


def to_period_end(dates: pd.Series | pd.Index, freq: str) -> pd.Series:
    """Map dates to the end of their period for M/Q/A data; leave D/W dates as they are.

    FRED stamps monthly and quarterly observations on the first day of the period
    (2024-07-01 means Q3 2024), so Q3 maps to 2024-09-30.
    """
    s = pd.to_datetime(pd.Series(dates))
    if s.dt.tz is not None:
        s = s.dt.tz_localize(None)
    if freq in ("D", "W"):
        return s.dt.normalize()
    if freq not in _PERIOD_FREQ:
        raise ValueError(f"unknown frequency {freq!r}")
    return s.dt.to_period(_PERIOD_FREQ[freq]).dt.to_timestamp(how="end").dt.normalize()


def parse_period_strings(values: pd.Series) -> pd.Series:
    """Parse SDMX-style period strings ('2024', '2024-Q3', '2024-07') to period-end dates."""
    v = values.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=v.index, dtype="datetime64[ns]")
    quarterly = v.str.match(r"^\d{4}-Q[1-4]$")
    monthly = v.str.match(r"^\d{4}-\d{2}$")
    annual = v.str.match(r"^\d{4}$")
    if quarterly.any():
        out[quarterly] = pd.PeriodIndex(v[quarterly], freq="Q").to_timestamp(how="end").normalize()
    if monthly.any():
        out[monthly] = pd.PeriodIndex(v[monthly], freq="M").to_timestamp(how="end").normalize()
    if annual.any():
        out[annual] = pd.PeriodIndex(v[annual], freq="Y").to_timestamp(how="end").normalize()
    return out
