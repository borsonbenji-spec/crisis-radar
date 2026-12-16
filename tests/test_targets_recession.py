import pandas as pd

from crisis_radar.data.fred import parse_csv
from crisis_radar.targets import recession
from tests.conftest import FIXTURES

SPEC = {"provisional_months": 12}


def _usrec() -> pd.Series:
    df = parse_csv((FIXTURES / "fred_USREC.csv").read_bytes(), "USREC", "M")
    return df.set_index("observation_date")["value"]


def _month(s: str) -> pd.Timestamp:
    return pd.Period(s, freq="M").to_timestamp(how="end").normalize()


def test_recessions_match_nber_reference_dates_exactly():
    nber = pd.read_csv(FIXTURES / "nber_cycles.csv", dtype=str)
    eps = recession.recession_episodes(_usrec())
    assert len(eps) == len(nber)
    for ep, ref in zip(eps.itertuples(), nber.itertuples(), strict=True):
        assert ep.end == _month(ref.trough)
        if pd.isna(ref.peak):
            assert ep.left_censored  # 1854: already in recession when the data start
        else:
            assert ep.start == _month(ref.peak) + pd.offsets.MonthEnd(1)  # month after peak


def test_labels_flag_the_months_before_each_onset():
    labels, _ = recession.labels(_usrec(), SPEC, [6, 12])
    six = labels[labels["horizon"] == 6].set_index("observation_date")
    assert six.loc["2007-07-31", "label"] == 1  # Jan 2008 onset is 6 months ahead
    assert six.loc["2007-06-30", "label"] == 0
    assert pd.isna(six.loc["2008-01-31", "label"])  # onset month excluded
    assert pd.isna(six.loc["2009-06-30", "label"])  # trough month still in recession
    assert six.loc["2009-07-31", "label"] == 0
    assert not six.loc["1854-12-31", "onset"]  # left-censored, not an onset


def test_provisional_months_are_dropped():
    usrec = _usrec()
    labels, _ = recession.labels(usrec, SPEC, [6])
    assert labels["observation_date"].max() == usrec.index.max() - pd.offsets.MonthEnd(12)
    assert labels.tail(6)["label"].isna().all()  # window reaches unknown months
