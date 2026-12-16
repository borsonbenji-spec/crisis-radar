"""Market prices from Yahoo Finance via ``yfinance`` (daily, full history)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from crisis_radar.data.base import FetchResult, fetch_one
from crisis_radar.data.dates import to_period_end
from crisis_radar.store import RawStore

SOURCE = "yfinance"
History = Callable[[str], pd.DataFrame]

_COLUMNS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}


def yf_history(ticker: str) -> pd.DataFrame:
    """Full daily history for ``ticker`` (unadjusted close plus adjusted close)."""
    import yfinance as yf  # imported lazily: slow import, network library

    return yf.Ticker(ticker).history(period="max", interval="1d", auto_adjust=False)


def normalize(hist: pd.DataFrame) -> pd.DataFrame:
    """yfinance frame -> ``observation_date`` (tz-naive exchange date) + OHLCV columns."""
    if hist.empty or "Close" not in hist.columns:
        raise ValueError("no price data returned")
    df = hist[[c for c in _COLUMNS if c in hist.columns]].rename(columns=_COLUMNS)
    dates = to_period_end(pd.Series(hist.index), "D")  # drops the timezone, keeps local date
    df.insert(0, "observation_date", dates.to_numpy())
    return df.dropna(subset=["close"]).reset_index(drop=True)


def fetch(
    specs: dict[str, dict[str, Any]],
    store: RawStore,
    history: History = yf_history,
    refresh: bool = False,
) -> list[FetchResult]:
    """Fetch every configured ticker."""

    def download(ticker: str):
        return normalize(history(ticker)), {"ticker": ticker, "freq": "D", "method": "yfinance"}

    return [fetch_one(store, SOURCE, t, lambda t=t: download(t), refresh) for t in specs]
