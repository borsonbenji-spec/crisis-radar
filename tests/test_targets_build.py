import numpy as np
import pandas as pd

from crisis_radar import config
from crisis_radar.data.fred import parse_csv
from crisis_radar.data.jst import parse_xlsx
from crisis_radar.targets import build
from tests.conftest import FIXTURES


def test_build_writes_labels_report_and_plot(store, tmp_path):
    usrec = parse_csv((FIXTURES / "fred_USREC.csv").read_bytes(), "USREC", "M")
    store.write(usrec, "fred", "USREC")
    closes = pd.read_parquet(FIXTURES / "yfinance_GSPC_close_1985_2023.parquet")
    store.write(closes, "yfinance", "^GSPC")
    weeks = pd.date_range("1993-12-31", "2023-12-29", freq="W-FRI")
    rng = np.random.default_rng(0)
    store.write(
        pd.DataFrame({"observation_date": weeks, "value": rng.normal(size=len(weeks))}),
        "fred",
        "STLFSI4",
    )
    store.write(parse_xlsx((FIXTURES / "jst_dataset.xlsx").read_bytes()), "jst", "jst_panel")

    ts = build.build(store, config.load("targets"))
    assert set(ts.labels["target"]) == {
        "equity_crash",
        "us_recession",
        "stress_regime",
        "banking_crisis",
        "currency_crisis",
    }
    assert set(ts.labels["label"].dropna().unique()) <= {0, 1}
    counts = build.summary(ts)
    assert (counts["positive"].loc["us_recession"] > 0).all()

    paths = build.write(ts, tmp_path / "processed", tmp_path / "reports")
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    text = paths[1].read_text()
    assert "| 1987-08-25 |" in text and "| 2008-01 | 2009-06 | yes |" in text
