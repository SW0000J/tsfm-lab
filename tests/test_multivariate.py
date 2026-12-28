"""동반 변수의 과거를 자르는 계산을 확인한다."""

import numpy as np
import pytest

from tsfm_lab.common.data import Companions, Series, Window


def make_window(length: int, start: int) -> Window:
    series = Series("d", "d", "item/v0", "H", np.arange(length, dtype=np.float64))
    return Window(series, 0, start, 4)


def test_same_group_history_matches_target_positions():
    window = make_window(20, 12)
    companions = Companions(np.stack([np.arange(20.0) * 10, np.arange(20.0) * 100]), 0)
    past = companions.history(window, 5)
    assert past.shape == (2, 5)
    # 대상 변수의 과거는 7 ~ 11번째 값이다. 동반 변수도 같은 자리여야 한다.
    assert np.array_equal(past[0], np.arange(7, 12) * 10.0)
    assert np.array_equal(window.history(5), np.arange(7.0, 12.0))


def test_other_group_history_is_aligned_at_the_end():
    window = make_window(20, 12)
    # 길이가 30인 다른 묶음의 변수. 끝을 맞추면 대상의 시점 t는 t + 10이다.
    companions = Companions(np.arange(30.0)[None, :], 10)
    assert np.array_equal(companions.history(window, 5)[0], np.arange(17.0, 22.0))


def test_missing_values_are_filled_and_short_history_is_rejected():
    window = make_window(20, 12)
    values = np.arange(20.0)[None, :].copy()
    values[0, 9] = np.nan
    past = Companions(values, 0).history(window, 5)
    assert np.isfinite(past).all()
    assert past[0, 2] == 8.0
    with pytest.raises(ValueError):
        Companions(np.arange(10.0)[None, :], -10).history(window, 5)
