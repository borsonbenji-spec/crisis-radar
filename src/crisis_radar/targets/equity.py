"""Equity crash target: bear markets (>= 20% peak-to-trough) on daily closes."""

from __future__ import annotations

from typing import Any

import pandas as pd

from crisis_radar.targets.labels import long_labels, monthly_index, to_month_end


def bear_markets(
    close: pd.Series,
    drawdown_threshold: float = 0.20,
    rally_threshold: float = 0.20,
    min_bull_months: float = 4,
) -> pd.DataFrame:
    """Bear-market episodes in a daily close series indexed by date.

    A bear starts when the close falls ``drawdown_threshold`` below the running peak
    and ends at the lowest close before a ``rally_threshold`` rise from it. A rally
    whose peak came less than ``min_bull_months`` after the trough is too short to be a
    bull market (Pagan-Sossounov style minimum phase length), so the bear resumes if
    the close then falls below the trough, and two bears separated by such a rally are
    merged. An episode still running at the end has ``ongoing``.
    """
    close = close.dropna().sort_index()
    raw: list[dict[str, Any]] = []
    if close.empty:
        return _episode_frame(raw)
    peak, peak_date = close.iloc[0], close.index[0]
    in_bear, ep = False, {}
    for date, price in close.items():
        if (
            not in_bear
            and raw
            and price < raw[-1]["trough"]
            and _short(raw[-1], peak_date, min_bull_months)
        ):
            ep, in_bear = raw.pop(), True  # rally too short: the previous bear resumes
            ep["trough_date"], ep["trough"] = date, price
            continue
        if not in_bear:
            if price > peak:
                peak, peak_date = price, date
            elif price <= peak * (1 - drawdown_threshold):
                in_bear = True
                ep = {
                    "peak_date": peak_date,
                    "peak": peak,
                    "breach_date": date,
                    "trough_date": date,
                    "trough": price,
                }
        elif price < ep["trough"]:
            ep["trough_date"], ep["trough"] = date, price
        elif price >= ep["trough"] * (1 + rally_threshold):
            raw.append({**ep, "ongoing": False})
            in_bear, peak, peak_date = False, price, date
    if in_bear:
        raw.append({**ep, "ongoing": True})
    return _episode_frame(_merge_short_bulls(raw, min_bull_months))


def _short(ep: dict[str, Any], next_peak_date: pd.Timestamp, min_bull_months: float) -> bool:
    """True if the rally from ``ep``'s trough to ``next_peak_date`` is shorter than allowed."""
    return (next_peak_date - ep["trough_date"]).days / 30.4375 < min_bull_months


def _merge_short_bulls(eps: list[dict[str, Any]], min_bull_months: float) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for ep in eps:
        if merged:
            prev = merged[-1]
            if _short(prev, ep["peak_date"], min_bull_months):
                if ep["trough"] < prev["trough"]:
                    prev["trough_date"], prev["trough"] = ep["trough_date"], ep["trough"]
                prev["ongoing"] = ep["ongoing"]
                prev["merged"] = prev.get("merged", 1) + 1
                continue
        merged.append({**ep, "merged": 1})
    return merged


def _episode_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    cols = ["peak_date", "peak", "breach_date", "trough_date", "trough", "ongoing", "merged"]
    df = pd.DataFrame(rows, columns=cols)
    df["drawdown"] = df["trough"] / df["peak"] - 1
    return df


def monthly_events(
    episodes: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, onset: str = "peak"
) -> tuple[pd.DatetimeIndex, pd.Series, pd.Series]:
    """Month-end index, onset flags and in-event flags (onset month to trough month)."""
    if onset not in ("peak", "breach"):
        raise ValueError("onset must be 'peak' or 'breach'")
    idx = monthly_index(start, end)
    is_onset = pd.Series(False, index=idx)
    inside = pd.Series(False, index=idx)
    for ep in episodes.itertuples():
        first = to_month_end([getattr(ep, f"{onset}_date")]).iloc[0]
        last = idx[-1] if ep.ongoing else to_month_end([ep.trough_date]).iloc[0]
        if first in is_onset.index:
            is_onset[first] = True
        inside[(idx >= first) & (idx <= last)] = True
    return idx, is_onset, inside & ~is_onset


def labels(close: pd.Series, spec: dict[str, Any], horizons: list[int]):
    """Equity-crash labels (long format) and the episode table."""
    eps = bear_markets(
        close, spec["drawdown_threshold"], spec["rally_threshold"], spec["min_bull_months"]
    )
    # The last month is only partly observed: label up to the previous month-end.
    end = close.index.max() - pd.offsets.MonthEnd(1)
    idx, onset, inside = monthly_events(eps, close.index.min(), end, spec["onset"])
    return long_labels(idx, onset, inside, horizons, "equity_crash", "USA"), eps
