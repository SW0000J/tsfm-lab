"""가중치 크기 이름과 크기 간 비교 계산을 확인한다."""

import numpy as np
import pandas as pd

from tsfm_lab.common.interface import split_name
from tsfm_lab.experiments.evaluate_sizes import log_ratio


def test_split_name():
    assert split_name("moirai") == ("moirai", None)
    assert split_name("moirai-base") == ("moirai", "base")
    # 베이스라인 이름의 밑줄은 크기 구분이 아니다.
    assert split_name("seasonal_naive") == ("seasonal_naive", None)


def scores(mase: list[float], loss: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dataset": ["a", "a", "b", "b"],
            "task": ["a1", "a1", "b1", "b1"],
            "mase": mase,
            "loss": loss,
            "weight": [1.0, 1.0, 1.0, 1.0],
        }
    )


def test_log_ratio_is_geometric_mean_over_datasets():
    small = scores([1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0])
    # 데이터셋 a에서는 절반, b에서는 두 배: 기하평균은 1이다.
    large = scores([0.5, 0.5, 4.0, 4.0], [2.0, 2.0, 0.5, 0.5])
    mase_ratio, wql_ratio = log_ratio(large, small)
    assert np.isclose(np.exp(mase_ratio), 1.0)
    assert np.isclose(np.exp(wql_ratio), 1.0)


def test_log_ratio_skips_windows_without_mase():
    small = scores([1.0, np.nan, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0])
    large = scores([0.5, np.nan, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0])
    mase_ratio, _ = log_ratio(large, small)
    # a는 0.5배, b는 1배: 기하평균은 sqrt(0.5).
    assert np.isclose(np.exp(mase_ratio), np.sqrt(0.5))
