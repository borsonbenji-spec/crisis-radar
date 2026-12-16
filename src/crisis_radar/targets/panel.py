"""Annual cross-country targets from the JST panel: banking and currency crises."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from crisis_radar.targets.labels import long_labels


def suppress_repeats(raw_onset: pd.Series, exclude_after: int) -> tuple[pd.Series, pd.Series]:
    """Keep an onset only if no kept onset occurred in the previous ``exclude_after`` periods.

    Returns (onset, in_event) where in_event marks the ``exclude_after`` periods after each
    kept onset. Missing flags count as "no event".
    """
    flags = raw_onset.fillna(0).astype(bool).to_numpy()
    onset = np.zeros(len(flags), bool)
    inside = np.zeros(len(flags), bool)
    last = -(10**9)
    for i, hit in enumerate(flags):
        if hit and i - last > exclude_after:
            onset[i], last = True, i
        elif i - last <= exclude_after:
            inside[i] = True
    return pd.Series(onset, raw_onset.index), pd.Series(inside, raw_onset.index)


def frankel_rose(xrusd: pd.Series, depreciation: float, acceleration: float) -> pd.Series:
    """Raw currency-crash flags: depreciation >= threshold and accelerating vs last year.

    ``xrusd`` is local currency per USD, so a rise is a depreciation. NaN where either
    year is missing.
    """
    dep = xrusd / xrusd.shift(1) - 1
    hit = (dep >= depreciation) & (dep - dep.shift(1) >= acceleration)
    return hit.astype(float).where(dep.notna() & dep.shift(1).notna())


def _country_labels(
    df: pd.DataFrame, raw: pd.Series, spec: dict[str, Any], target: str, country: str
) -> pd.DataFrame:
    valid = raw.notna()
    years = df.loc[valid, "observation_date"]
    onset, inside = suppress_repeats(raw[valid], spec["exclude_years_after"])
    return long_labels(
        pd.DatetimeIndex(years),
        onset,
        inside,
        spec["horizons"],
        target,
        country,
        periods_per_horizon_month=1 / 12,
    )


def labels(jst: pd.DataFrame, target: str, spec: dict[str, Any]):
    """Labels (long format) and onset table for ``banking_crisis`` or ``currency_crisis``."""
    frames, events = [], []
    for country, df in jst.sort_values(["country", "year"]).groupby("country"):
        df = df.reset_index(drop=True)
        if target == "banking_crisis":
            raw = df["crisisJST"]
        elif target == "currency_crisis":
            raw = frankel_rose(
                df["xrusd"], spec["depreciation_threshold"], spec["acceleration_threshold"]
            )
        else:
            raise ValueError(f"unknown panel target {target!r}")
        lab = _country_labels(df, raw, spec, target, country)
        frames.append(lab)
        first = lab[lab["horizon"] == spec["horizons"][0]]
        events.append(
            pd.DataFrame(
                {"country": country, "year": first.loc[first["onset"], "observation_date"].dt.year}
            )
        )
    return pd.concat(frames, ignore_index=True), pd.concat(events, ignore_index=True)
