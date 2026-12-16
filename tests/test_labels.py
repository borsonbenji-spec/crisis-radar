import numpy as np
import pandas as pd
import pytest

from crisis_radar.targets.labels import episodes_from_flag, fill_short_gaps, onset_labels


def _s(values):
    return pd.Series(values, index=range(len(values)), dtype=bool)


def _labels(onset, inside, h):
    return onset_labels(_s(onset), _s(inside), h).tolist()


def test_onset_within_horizon_is_positive():
    #           0  1  2  3  4  5
    onset = [0, 0, 0, 1, 0, 0]
    inside = [0, 0, 0, 0, 1, 0]
    out = _labels(onset, inside, 2)
    assert out[:3] == [0.0, 1.0, 1.0]  # t=1,2 see the onset at 3 within 2 periods
    assert np.isnan(out[3]) and np.isnan(out[4])  # onset and in-event excluded


def test_window_past_end_is_unknown_unless_onset_seen():
    out = _labels([0, 0, 0, 0, 1], [0, 0, 0, 0, 0], 3)
    assert out[0] == 0.0  # window 1..3 fully observed, no onset
    assert out[1] == 1.0 and out[2] == 1.0 and out[3] == 1.0  # onset at 4 is observed
    out = _labels([0, 0, 0, 0, 0], [0, 0, 0, 0, 0], 3)
    assert out[1] == 0.0 and all(np.isnan(out[2:]))  # t=2: window 3..5 runs past the end


def test_onset_in_first_period_and_horizon_one():
    out = _labels([1, 0, 1], [0, 0, 0], 1)
    assert np.isnan(out[0]) and out[1] == 1.0 and np.isnan(out[2])


def test_horizon_must_be_positive():
    with pytest.raises(ValueError):
        onset_labels(_s([0]), _s([0]), 0)


def test_episodes_from_flag_marks_left_censoring():
    eps = episodes_from_flag(_s([1, 1, 0, 1, 0, 0, 1]))
    assert eps["start"].tolist() == [0, 3, 6]
    assert eps["end"].tolist() == [1, 3, 6]
    assert eps["left_censored"].tolist() == [True, False, False]


def test_fill_short_gaps():
    assert fill_short_gaps(_s([1, 0, 0, 1, 0, 0, 0, 1]), 2).tolist() == [
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        True,
    ]
    assert fill_short_gaps(_s([0, 0, 1]), 2).tolist() == [False, False, True]  # leading gap kept
