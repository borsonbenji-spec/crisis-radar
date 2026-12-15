import pandas as pd

from crisis_radar import config


def test_sources_valid():
    assert config.validate_sources(config.load("sources")) == []


def test_target_series_are_marked_as_targets():
    fred = config.load("sources")["fred"]
    assert fred["USREC"]["role"] == "target"


def test_holdout_start_is_2015():
    assert pd.Timestamp(config.load("targets")["holdout_start"]) == pd.Timestamp("2015-01-31")


def test_horizons():
    assert config.load("targets")["horizons"] == [6, 12]
