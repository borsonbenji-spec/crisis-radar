import numpy as np
import pandas as pd
import pytest

from crisis_radar.targets import panel, stress
from crisis_radar.targets.stress import regime_flag

PANEL_SPEC = {
    "horizons": [12, 24],
    "exclude_years_after": 2,
    "depreciation_threshold": 0.30,
    "acceleration_threshold": 0.10,
}


def test_suppress_repeats_counts_one_crisis_per_window():
    onset, inside = panel.suppress_repeats(pd.Series([1, 1, 0, 1, 0, 0, 1, np.nan]), 2)
    assert onset.tolist() == [True, False, False, True, False, False, True, False]
    assert inside.tolist() == [False, True, True, False, True, True, False, True]


@pytest.mark.parametrize(
    ("rates", "expected"),
    [
        ([1.0, 1.0, 1.30], 1.0),  # 30% depreciation, accelerating from 0
        ([1.0, 1.0, 1.29], 0.0),  # just under the threshold
        ([1.0, 1.25, 1.65], 0.0),  # 32% but only 7 points faster than last year's 25%
        ([1.0, 0.8, 1.04], 1.0),  # 30% after an appreciation
    ],
)
def test_frankel_rose_thresholds(rates, expected):
    out = panel.frankel_rose(pd.Series(rates), 0.30, 0.10)
    assert np.isnan(out.iloc[0]) and np.isnan(out.iloc[1])  # needs two prior years
    assert out.iloc[2] == expected


def test_panel_labels_annual_horizons():
    years = range(2000, 2008)
    jst = pd.DataFrame(
        {
            "country": "AAA",
            "year": list(years),
            "observation_date": [pd.Timestamp(f"{y}-12-31") for y in years],
            "crisisJST": [0, 0, 0, 1, 0, 0, 0, 0],
        }
    )
    labels, events = panel.labels(jst, "banking_crisis", PANEL_SPEC)
    one = labels[labels["horizon"] == 12].set_index("observation_date")["label"]
    two = labels[labels["horizon"] == 24].set_index("observation_date")["label"]
    assert one.loc["2002-12-31"] == 1 and one.loc["2001-12-31"] == 0
    assert two.loc["2001-12-31"] == 1 and two.loc["2000-12-31"] == 0
    assert one.loc["2003-12-31":"2005-12-31"].isna().all()  # onset + 2 years excluded
    assert one.loc["2006-12-31"] == 0 and pd.isna(one.loc["2007-12-31"])  # last year unknown
    assert events.to_dict("records") == [{"country": "AAA", "year": 2003}]


def test_panel_rejects_unknown_target():
    with pytest.raises(ValueError):
        panel.labels(pd.DataFrame({"country": [], "year": []}), "bogus", PANEL_SPEC)


def test_stress_threshold_uses_no_future_data():
    s = pd.Series(
        np.arange(100, dtype=float), index=pd.date_range("2000-01-31", periods=100, freq="ME")
    )
    base = regime_flag(s, 0.9, 60)
    changed = s.copy()
    changed.iloc[80:] = 1e6  # change only the future
    assert base.iloc[:80].equals(regime_flag(changed, 0.9, 60).iloc[:80])
    assert base.iloc[:59].isna().all() and base.iloc[59:].notna().all()


def test_stress_labels_merge_short_dips():
    idx = pd.date_range("1990-01-07", periods=150 * 4, freq="W")
    values = np.zeros(len(idx))
    months = pd.Series(idx).dt.to_period("M")
    month_no = (months - months.iloc[0]).apply(lambda d: d.n).to_numpy()
    values[(month_no >= 100) & (month_no < 103)] = 10  # regime
    values[(month_no >= 105) & (month_no < 107)] = 10  # after a 2-month dip
    spec = {"percentile": 0.9, "min_history_months": 60, "merge_gap_months": 2}
    _, eps = stress.labels(pd.Series(values, idx), spec, [6])
    assert len(eps) == 1
    _, eps = stress.labels(pd.Series(values, idx), {**spec, "merge_gap_months": 1}, [6])
    assert len(eps) == 2
