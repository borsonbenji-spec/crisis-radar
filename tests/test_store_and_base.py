import pandas as pd
import pytest

from crisis_radar.data.base import fetch_one
from crisis_radar.data.dates import parse_period_strings, to_period_end
from crisis_radar.store import safe_name


def _frame():
    return pd.DataFrame({"observation_date": pd.to_datetime(["2020-01-31"]), "value": [1.0]})


def test_write_read_roundtrip_with_metadata(store):
    store.write(_frame(), "fred", "^ODD/ID", url="http://x")
    meta = store.meta("fred", "^ODD/ID")
    assert meta["source"] == "fred" and meta["series_id"] == "^ODD/ID"
    assert meta["url"] == "http://x" and meta["rows"] == 1 and meta["fetched_at"]
    assert store.read("fred", "^ODD/ID")["value"].tolist() == [1.0]
    assert store.catalog().shape[0] == 1
    assert store.duckdb().execute("select count(*) from fred___ODD_ID").fetchone()[0] == 1


def test_write_requires_observation_date(store):
    with pytest.raises(ValueError):
        store.write(pd.DataFrame({"x": [1]}), "fred", "X")


def test_safe_name():
    assert safe_name("^GSPC") == "_GSPC" and safe_name("DX-Y.NYB") == "DX-Y.NYB"


def test_fetch_one_skips_cached_and_refreshes(store):
    calls = []

    def download():
        calls.append(1)
        return _frame(), {}

    assert fetch_one(store, "s", "A", download).status == "ok"
    assert fetch_one(store, "s", "A", download).status == "cached"
    assert len(calls) == 1
    assert fetch_one(store, "s", "A", download, refresh=True).status == "ok"
    assert len(calls) == 2


def test_fetch_one_records_failures_and_writes_nothing(store):
    def boom():
        raise RuntimeError("down")

    res = fetch_one(store, "s", "B", boom)
    assert res.status == "failed" and "down" in res.error
    assert not store.exists("s", "B")


def test_fetch_one_rejects_empty_download(store):
    res = fetch_one(store, "s", "C", lambda: (_frame().iloc[:0], {}))
    assert res.status == "failed"


def test_to_period_end():
    d = pd.Series(["2024-07-01", "2024-02-01"])
    assert to_period_end(d, "Q").dt.strftime("%Y-%m-%d").tolist() == ["2024-09-30", "2024-03-31"]
    assert to_period_end(d, "M").dt.strftime("%Y-%m-%d").tolist() == ["2024-07-31", "2024-02-29"]
    assert to_period_end(d, "D").dt.strftime("%Y-%m-%d").tolist() == ["2024-07-01", "2024-02-01"]
    tz = pd.Series(pd.to_datetime(["2024-01-05 00:00"]).tz_localize("America/New_York"))
    out = to_period_end(tz, "D")
    assert out.dt.tz is None and out.iloc[0] == pd.Timestamp("2024-01-05")


def test_parse_period_strings():
    out = parse_period_strings(pd.Series(["2020", "1961-Q2", "2026-05"]))
    assert out.dt.strftime("%Y-%m-%d").tolist() == ["2020-12-31", "1961-06-30", "2026-05-31"]
