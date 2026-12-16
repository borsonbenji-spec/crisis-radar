"""Each fetcher against recorded (trimmed, real) responses in tests/fixtures/."""

import pandas as pd
import pytest

from crisis_radar import config
from crisis_radar.data import bis, fred, http, jst, markets, oecd, shiller, worldbank
from tests.conftest import FIXTURES, FakeGet

SOURCES = config.load("sources")


# --- FRED -------------------------------------------------------------------
def test_fred_weekly_daily_dates_kept(store):
    get = FakeGet({"id=NFCI": "fred_NFCI.csv"})
    res = fred.fetch({"NFCI": SOURCES["fred"]["NFCI"]}, store, get=get)
    assert res[0].status == "ok"
    df = store.read("fred", "NFCI")
    assert list(df.columns) == ["observation_date", "value"]
    assert df["observation_date"].iloc[0] == pd.Timestamp("1971-01-08")
    assert store.meta("fred", "NFCI")["method"] == "fredgraph_csv"


def test_fred_monthly_and_quarterly_become_period_end(store):
    get = FakeGet({"id=UNRATE": "fred_UNRATE.csv", "id=GDPC1": "fred_GDPC1.csv"})
    specs = {k: SOURCES["fred"][k] for k in ("UNRATE", "GDPC1")}
    assert all(r.status == "ok" for r in fred.fetch(specs, store, get=get))
    assert store.read("fred", "UNRATE")["observation_date"].iloc[0] == pd.Timestamp("1948-01-31")
    gdp = store.read("fred", "GDPC1")["observation_date"]
    assert gdp.iloc[0] == pd.Timestamp("1947-03-31")
    assert gdp.dt.is_quarter_end.all()


def test_fred_missing_dot_values_become_nan_and_dropped():
    content = b"observation_date,X\n2020-01-01,1.5\n2020-01-02,.\n"
    df = fred.parse_csv(content, "X", "D")
    assert df["value"].tolist() == [1.5]


def test_fred_html_error_page_fails(store):
    get = FakeGet({"id=X": b"<html>error</html>"})
    res = fred.fetch({"X": {"freq": "D"}}, store, get=get)
    assert res[0].status == "failed"


# --- yfinance ---------------------------------------------------------------
def _recorded_history(_ticker):
    df = pd.read_csv(FIXTURES / "yfinance_GSPC.csv", index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    return df


def test_yfinance_normalizes_dates_and_columns(store):
    res = markets.fetch({"^GSPC": {}}, store, history=_recorded_history)
    assert res[0].status == "ok"
    df = store.read("yfinance", "^GSPC")
    assert {"observation_date", "close", "adj_close"} <= set(df.columns)
    assert df["observation_date"].dt.tz is None
    assert df["observation_date"].iloc[0] == pd.Timestamp("1928-01-10")


def test_yfinance_empty_history_fails(store):
    res = markets.fetch({"BAD": {}}, store, history=lambda t: pd.DataFrame())
    assert res[0].status == "failed"


# --- World Bank -------------------------------------------------------------
def test_worldbank_bulk_zip(store):
    get = FakeGet({"NY.GDP.MKTP.KD.ZG?downloadformat=csv": "worldbank_NY.GDP.MKTP.KD.ZG.zip"})
    res = worldbank.fetch({"NY.GDP.MKTP.KD.ZG": {}}, ["USA", "DEU", "XXX"], store, get=get)
    assert res[0].status == "ok", res[0].error
    df = store.read("worldbank", "NY.GDP.MKTP.KD.ZG")
    assert {"USA", "DEU"} <= set(df["country"])
    assert df["observation_date"].dt.is_year_end.all()
    assert df["value"].notna().all()
    meta = store.meta("worldbank", "NY.GDP.MKTP.KD.ZG")
    assert meta["countries_missing"] == ["XXX"] and meta["source_last_updated"]


def test_worldbank_firewall_page_fails():
    with pytest.raises(http.FetchError, match="not a zip"):
        worldbank.parse_bulk_zip(b"<!DOCTYPE html><title>5xx Error Page</title>", "X")


# --- OECD -------------------------------------------------------------------
def test_oecd_cli(store):
    get = FakeGet({"DF_CLI": "oecd_cli.csv"})
    res = oecd.fetch(SOURCES["oecd"], ["USA", "DEU"], store, get=get)
    assert res[0].status == "ok"
    df = store.read("oecd", "cli")
    assert set(df["country"]) == {"USA", "DEU"}
    assert (df["measure"] == "LI").all()
    assert df["observation_date"].min() == pd.Timestamp("2025-01-31")
    assert "USA+DEU.M.LI" in get.calls[0][0]


# --- BIS --------------------------------------------------------------------
def test_bis_bulk_zip(store):
    get = FakeGet({"WS_CREDIT_GAP": "bis_WS_CREDIT_GAP_csv_flat.zip"})
    res = bis.fetch({"WS_CREDIT_GAP": {}}, store, get=get)
    assert res[0].status == "ok"
    df = store.read("bis", "WS_CREDIT_GAP")
    assert {"observation_date", "value", "BORROWERS_CTY", "CG_DTYPE"} <= set(df.columns)
    assert not df["BORROWERS_CTY"].str.contains(":").any()  # codes only, labels stripped
    assert df["observation_date"].dt.is_quarter_end.all()


def test_bis_not_a_zip_fails():
    with pytest.raises(http.FetchError):
        bis.parse_zip(b"<html>")


# --- JST --------------------------------------------------------------------
def test_jst_discovers_link_and_parses(store):
    get = FakeGet({"macrohistory.net/database": "jst_page.html", "JSTdataset": "jst_dataset.xlsx"})
    res = jst.fetch(SOURCES["jst"], store, get=get)
    assert res[0].status == "ok", res[0].error
    df = store.read("jst", "jst_panel")
    assert {"country", "year", "crisisJST"} <= set(df.columns)
    assert df["observation_date"].dt.is_year_end.all()
    assert store.meta("jst", "jst_panel")["file"].startswith("JSTdataset")


def test_find_link_errors_when_layout_changes():
    with pytest.raises(http.FetchError, match="layout"):
        http.find_link('<a href="/other.pdf">', r"JSTdatasetR\d+\.xlsx", "https://x.org/")


def test_find_link_protocol_relative():
    html = '<a href="//img1.wsimg.com/a/ie_data.xls?ver=1">'
    assert http.find_link(html, r"ie_data\.xls", "https://shillerdata.com/").startswith(
        "https://img1.wsimg.com/"
    )


# --- Shiller ----------------------------------------------------------------
def test_shiller_parses_data_sheet(store):
    get = FakeGet({"shillerdata.com": "shiller_page.html", "ie_data.xls": "shiller_ie_data.xlsx"})
    res = shiller.fetch(SOURCES["shiller"], store, get=get)
    assert res[0].status == "ok", res[0].error
    df = store.read("shiller", "ie_data")
    assert df["observation_date"].iloc[0] == pd.Timestamp("1871-01-31")
    assert df["price"].iloc[0] == pytest.approx(4.44)
    assert {"cape", "earnings", "cpi", "gs10"} <= set(df.columns)
    assert df["observation_date"].is_monotonic_increasing
    assert any("CPI" in n for n in store.meta("shiller", "ie_data")["notes"])


@pytest.mark.parametrize(
    ("code", "expected"),
    [(1871.01, "1871-01-31"), (1871.1, "1871-10-31"), ("2026.12", "2026-12-31")],
)
def test_shiller_date_codes(code, expected):
    assert shiller.parse_date_code(code) == pd.Timestamp(expected)
