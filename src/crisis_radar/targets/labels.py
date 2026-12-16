"""Generic onset labelling shared by every target.

Works on a regular series (one row per month, or per year for annual panels):

    label[t] = NaN  if t is inside an event (the onset period included)
             = 1    if an event starts in t+1 .. t+h
             = NaN  if the window t+1 .. t+h runs past the data and no onset was seen
             = 0    otherwise
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def onset_labels(onset: pd.Series, in_event: pd.Series, h: int) -> pd.Series:
    """Forward-looking onset labels over ``h`` periods (see module docstring)."""
    if h < 1:
        raise ValueError("horizon must be at least one period")
    on = onset.fillna(False).astype(bool).to_numpy()
    inside = (in_event.fillna(False).astype(bool) | onset.fillna(False).astype(bool)).to_numpy()
    n = len(on)
    out = np.full(n, np.nan)
    for t in range(n):
        if inside[t]:
            continue
        window = on[t + 1 : t + 1 + h]
        if window.any():
            out[t] = 1.0
        elif t + h <= n - 1:
            out[t] = 0.0
    return pd.Series(out, index=onset.index, name=f"label_{h}")


def episodes_from_flag(flag: pd.Series) -> pd.DataFrame:
    """Contiguous runs of True in a regular boolean series -> ``start, end`` rows.

    A run that is already under way in the first period has ``left_censored=True``:
    its true start is not observed, so it must not be used as an onset.
    """
    f = flag.fillna(False).astype(bool)
    starts = f & ~f.shift(1, fill_value=False)
    ends = f & ~f.shift(-1, fill_value=False)
    out = pd.DataFrame({"start": f.index[starts.to_numpy()], "end": f.index[ends.to_numpy()]})
    out["left_censored"] = out["start"] == f.index[0] if len(f) else []
    return out


def fill_short_gaps(flag: pd.Series, max_gap: int) -> pd.Series:
    """Set runs of at most ``max_gap`` False periods between two True runs to True."""
    f = flag.fillna(False).astype(bool).to_numpy().copy()
    true_at = f.nonzero()[0]
    for a, b in zip(true_at[:-1], true_at[1:], strict=True):
        if 1 < b - a <= max_gap + 1:
            f[a:b] = True
    return pd.Series(f, index=flag.index)


def monthly_index(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Month-end dates from ``start`` to ``end`` inclusive."""
    return pd.date_range(start + pd.offsets.MonthEnd(0), end + pd.offsets.MonthEnd(0), freq="ME")


def to_month_end(dates: pd.Series | pd.DatetimeIndex) -> pd.Series:
    return (
        pd.Series(pd.to_datetime(dates)).dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    )


def long_labels(
    index: pd.DatetimeIndex,
    onset: pd.Series,
    in_event: pd.Series,
    horizons: list[int],
    target: str,
    country: str,
    periods_per_horizon_month: float = 1.0,
) -> pd.DataFrame:
    """Labels for several horizons in long format (one row per date and horizon)."""
    frames = []
    for h in horizons:
        steps = int(round(h * periods_per_horizon_month))
        lab = onset_labels(onset, in_event, steps)
        frames.append(
            pd.DataFrame(
                {
                    "observation_date": index,
                    "country": country,
                    "target": target,
                    "horizon": h,
                    "label": lab.to_numpy(),
                    "in_event": (in_event | onset).to_numpy(),
                    "onset": onset.to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
