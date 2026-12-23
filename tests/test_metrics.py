"""지표를 손으로 계산할 수 있는 작은 예시로 확인한다."""

import numpy as np
import pytest

from tsfm_lab.common.metrics import (
    geometric_mean,
    mase,
    quantile_loss_sum,
    seasonal_error,
    weighted_quantile_loss,
)


def test_seasonal_error_uses_value_one_season_before():
    history = np.array([1.0, 2.0, 4.0, 2.0, 5.0, 1.0])
    # 주기 2: |4-1|, |2-2|, |5-4|, |1-2| -> 평균 1.25
    assert seasonal_error(history, 2) == pytest.approx(1.25)


def test_seasonal_error_short_history_falls_back_to_previous_value():
    assert seasonal_error(np.array([1.0, 3.0, 6.0]), 10) == pytest.approx(2.5)


def test_mase_divides_mean_absolute_error_by_scale():
    target = np.array([10.0, 12.0])
    point = np.array([11.0, 9.0])
    assert mase(target, point, 2.0) == pytest.approx(1.0)


def test_mase_ignores_missing_targets_and_rejects_zero_scale():
    target = np.array([10.0, np.nan])
    assert mase(target, np.array([12.0, 0.0]), 1.0) == pytest.approx(2.0)
    assert np.isnan(mase(target, np.array([12.0, 0.0]), 0.0))


def test_quantile_loss_matches_pinball_definition():
    target = np.array([10.0])
    forecast = np.array([[8.0], [10.0], [13.0]])
    quantiles = np.array([0.1, 0.5, 0.9])
    # 0.1: 2*0.1*2 = 0.4, 0.5: 0, 0.9: 2*(1-0.9)*3 = 0.6
    assert quantile_loss_sum(target, forecast, quantiles) == pytest.approx(
        [0.4, 0.0, 0.6]
    )


def test_median_quantile_loss_equals_absolute_error():
    target = np.array([3.0, 7.0])
    forecast = np.array([[5.0, 4.0]])
    loss = quantile_loss_sum(target, forecast, np.array([0.5]))
    assert loss == pytest.approx([5.0])


def test_weighted_quantile_loss_normalizes_by_absolute_target():
    assert weighted_quantile_loss(np.array([2.0, 4.0]), 10.0) == pytest.approx(0.3)
    assert np.isnan(weighted_quantile_loss(np.array([2.0]), 0.0))


def test_geometric_mean_skips_invalid_values():
    assert geometric_mean([2.0, 8.0, float("nan"), 0.0]) == pytest.approx(4.0)
