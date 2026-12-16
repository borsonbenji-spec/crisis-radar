"""US recession target from FRED USREC (1 from the month after the NBER peak to the trough)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from crisis_radar.targets.labels import episodes_from_flag, long_labels


def recession_episodes(usrec: pd.Series) -> pd.DataFrame:
    """``start`` (first recession month), ``end`` (trough month) of each recession."""
    return episodes_from_flag(usrec.astype(bool))


def labels(usrec: pd.Series, spec: dict[str, Any], horizons: list[int]):
    """Recession labels (long format) and the episode table.

    The last ``provisional_months`` of USREC are dropped: the NBER announces peaks
    4-21 months after the fact, so recent zeros are not yet reliable.
    """
    usrec = usrec.sort_index()
    if spec.get("provisional_months"):
        usrec = usrec.iloc[: -spec["provisional_months"]]
    eps = recession_episodes(usrec)
    flag = usrec.astype(bool)
    onset = pd.Series(False, index=usrec.index)
    onset[eps.loc[~eps["left_censored"], "start"]] = True
    inside = flag & ~onset
    return long_labels(usrec.index, onset, inside, horizons, "us_recession", "USA"), eps
