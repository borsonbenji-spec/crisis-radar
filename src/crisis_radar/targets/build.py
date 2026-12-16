"""Build every target from the raw cache: labels, event tables, report and plot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from crisis_radar.store import RawStore
from crisis_radar.targets import equity, panel, recession, stress


@dataclass
class TargetSet:
    """All labels in long format plus the event table behind each target."""

    labels: pd.DataFrame
    events: dict[str, pd.DataFrame]


def _series(store: RawStore, source: str, sid: str, column: str = "value") -> pd.Series:
    df = store.read(source, sid)
    return df.set_index("observation_date")[column].sort_index()


def build(store: RawStore, cfg: dict[str, Any]) -> TargetSet:
    """Build labels for every configured target."""
    t, horizons = cfg["targets"], cfg["horizons"]
    frames, events = [], {}

    lab, events["equity_crash"] = equity.labels(
        _series(store, "yfinance", "^GSPC", "close"), t["equity_crash"], horizons
    )
    frames.append(lab)
    lab, events["us_recession"] = recession.labels(
        _series(store, "fred", "USREC"), t["us_recession"], horizons
    )
    frames.append(lab)
    lab, events["stress_regime"] = stress.labels(
        _series(store, "fred", "STLFSI4"), t["stress_regime"], horizons
    )
    frames.append(lab)
    jst = store.read("jst", "jst_panel")
    for name in ("banking_crisis", "currency_crisis"):
        lab, events[name] = panel.labels(jst, name, t[name])
        frames.append(lab)

    labels = pd.concat(frames, ignore_index=True)
    labels["label"] = labels["label"].astype("Float64")
    return TargetSet(labels, events)


def summary(ts: TargetSet) -> pd.DataFrame:
    """Rows, positives, negatives and excluded rows per target and horizon."""
    g = ts.labels.groupby(["target", "horizon"])["label"]
    return pd.DataFrame(
        {
            "rows": g.size(),
            "positive": g.apply(lambda s: int((s == 1).sum())),
            "negative": g.apply(lambda s: int((s == 0).sum())),
            "excluded": g.apply(lambda s: int(s.isna().sum())),
        }
    )


def write(ts: TargetSet, processed: Path, reports: Path) -> list[Path]:
    """Write the label parquet, a markdown event list and the event plot."""
    from crisis_radar.targets.report import event_markdown, plot_events

    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    out = [
        processed / "targets.parquet",
        reports / "target_events.md",
        reports / "target_events.png",
    ]
    ts.labels.to_parquet(out[0], index=False)
    out[1].write_text(event_markdown(ts, summary(ts)))
    plot_events(ts, out[2])
    return out
