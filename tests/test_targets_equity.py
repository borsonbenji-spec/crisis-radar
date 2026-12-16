import pandas as pd
import pytest

from crisis_radar.targets.equity import bear_markets, monthly_events
from tests.conftest import FIXTURES


def _daily(prices, start="2000-01-03", freq="B"):
    return pd.Series(
        prices, index=pd.date_range(start, periods=len(prices), freq=freq), dtype=float
    )


def test_exactly_twenty_percent_is_a_bear_and_just_under_is_not():
    assert len(bear_markets(_daily([100, 80, 100]))) == 1
    assert len(bear_markets(_daily([100, 80.01, 100]))) == 0


def test_episode_dates_and_drawdown():
    eps = bear_markets(_daily([90, 100, 90, 79, 70, 75, 90]))
    e = eps.iloc[0]
    assert e.peak == 100 and e.trough == 70 and e.drawdown == pytest.approx(-0.30)
    assert e.breach_date < e.trough_date and not e.ongoing


def test_ongoing_bear_at_end_of_data():
    eps = bear_markets(_daily([100, 90, 75, 74]))
    assert eps["ongoing"].tolist() == [True]


def test_empty_and_monotonic():
    assert bear_markets(pd.Series(dtype=float)).empty
    assert bear_markets(_daily(range(1, 50))).empty


def test_short_rally_merges_two_bears():
    # 100 -> 70 (bear), +29% rally to 90, then -20% to 72 (above the first trough).
    prices = [100, 70, 90, 72, 95]
    short = bear_markets(_daily(prices, freq="W"), min_bull_months=4)
    assert len(short) == 1 and short.iloc[0].trough == 70 and short.iloc[0].merged == 2
    long = bear_markets(_daily(prices, freq="6ME"), min_bull_months=4)
    assert len(long) == 2  # the same rally lasting six months is a real bull market


def test_lower_low_after_short_rally_resumes_the_bear():
    # 2002 pattern: 20.7% rally for a month, then a lower low without a new 20% fall.
    prices = [100, 79.8, 96.3, 77.7, 95.0]
    eps = bear_markets(_daily(prices, freq="W"), min_bull_months=4)
    assert len(eps) == 1 and eps.iloc[0].trough == 77.7


def test_monthly_events_peak_vs_breach_onset():
    eps = bear_markets(_daily([100, 90, 79, 95], freq="ME"))
    idx, onset, inside = monthly_events(eps, pd.Timestamp("2000-01-31"), pd.Timestamp("2000-06-30"))
    assert list(idx[onset]) == [pd.Timestamp("2000-01-31")]
    assert list(idx[inside]) == [pd.Timestamp("2000-02-29"), pd.Timestamp("2000-03-31")]
    idx, onset, _ = monthly_events(
        eps, pd.Timestamp("2000-01-31"), pd.Timestamp("2000-06-30"), onset="breach"
    )
    assert list(idx[onset]) == [pd.Timestamp("2000-03-31")]
    with pytest.raises(ValueError):
        monthly_events(eps, idx[0], idx[-1], onset="trough")


def test_recorded_sp500_crashes_1985_2023():
    """The plan's manual check: 1987, 2000-02, 2007-09, 2020 and 2022, nothing else."""
    df = pd.read_parquet(FIXTURES / "yfinance_GSPC_close_1985_2023.parquet")
    eps = bear_markets(df.set_index("observation_date")["close"])
    got = [(f"{e.peak_date:%Y-%m-%d}", f"{e.trough_date:%Y-%m-%d}") for e in eps.itertuples()]
    assert got == [
        ("1987-08-25", "1987-12-04"),
        ("2000-03-24", "2002-10-09"),
        ("2007-10-09", "2009-03-09"),
        ("2020-02-19", "2020-03-23"),
        ("2022-01-03", "2022-10-12"),
    ]
    assert eps["drawdown"].round(3).tolist() == [-0.335, -0.491, -0.568, -0.339, -0.254]
