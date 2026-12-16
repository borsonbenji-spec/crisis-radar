"""Optional stress-regime target: STLFSI4 above its expanding 90th percentile."""

from __future__ import annotations

from typing import Any

import pandas as pd

from crisis_radar.targets.labels import episodes_from_flag, fill_short_gaps, long_labels


def regime_flag(monthly: pd.Series, percentile: float, min_history: int) -> pd.Series:
    """True where the value exceeds the expanding percentile of all values up to that month.

    Months before ``min_history`` observations are NaN (threshold not yet defined).
    """
    threshold = monthly.expanding(min_periods=min_history).quantile(percentile)
    flag = (monthly > threshold).astype(float)
    return flag.where(threshold.notna())


def labels(stress: pd.Series, spec: dict[str, Any], horizons: list[int]):
    """Stress-regime labels (long format) and the episode table (monthly, last value)."""
    monthly = stress.sort_index().resample("ME").last().dropna()
    # The last month is only partly observed.
    monthly = monthly.iloc[:-1]
    flag = regime_flag(monthly, spec["percentile"], spec["min_history_months"]).dropna()
    flag = fill_short_gaps(flag.astype(bool), spec.get("merge_gap_months", 0))
    eps = episodes_from_flag(flag)
    onset = pd.Series(False, index=flag.index)
    onset[eps.loc[~eps["left_censored"], "start"]] = True
    inside = flag.astype(bool) & ~onset
    return long_labels(flag.index, onset, inside, horizons, "stress_regime", "USA"), eps
