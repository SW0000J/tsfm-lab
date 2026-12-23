"""평가 지표. 모든 모델의 점수는 이 파일의 함수로만 계산한다."""

import numpy as np


def seasonal_error(history: np.ndarray, season: int) -> float:
    """과거 구간에서 한 주기 전 값으로 예측했을 때의 평균 절대 오차.

    MASE의 분모다. 과거가 한 주기보다 짧으면 바로 앞 값과 비교한다.
    """
    history = history[~np.isnan(history)]
    if len(history) <= season:
        season = 1
    if len(history) <= season:
        return float("nan")
    return float(np.mean(np.abs(history[season:] - history[:-season])))


def mase(target: np.ndarray, point: np.ndarray, scale: float) -> float:
    """절대 오차의 평균을 seasonal_error로 나눈 값. 계산할 수 없으면 NaN."""
    mask = ~np.isnan(target)
    if not mask.any() or not np.isfinite(scale) or scale <= 0:
        return float("nan")
    return float(np.mean(np.abs(target[mask] - point[mask])) / scale)


def quantile_loss_sum(
    target: np.ndarray, forecast: np.ndarray, quantiles: np.ndarray
) -> np.ndarray:
    """분위수마다 핀볼 손실의 합에 2를 곱한 값. forecast의 모양은 [분위수, 예측 길이]."""
    mask = ~np.isnan(target)
    diff = target[None, mask] - forecast[:, mask]
    loss = np.maximum(quantiles[:, None] * diff, (quantiles[:, None] - 1.0) * diff)
    return 2.0 * loss.sum(axis=1)


def weighted_quantile_loss(loss_sum: np.ndarray, abs_target_sum: float) -> float:
    """WQL: 분위수별 손실 합을 정답 절댓값의 합으로 나눠 분위수에 대해 평균한다.

    loss_sum은 한 과제에 속한 모든 평가 구간의 quantile_loss_sum을 더한 값이다.
    """
    if abs_target_sum <= 0:
        return float("nan")
    return float(np.mean(loss_sum / abs_target_sum))


def geometric_mean(values: list[float]) -> float:
    """양수이고 유한한 값만으로 기하평균을 낸다. 그런 값이 없으면 NaN."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if len(arr) == 0:
        return float("nan")
    return float(np.exp(np.mean(np.log(arr))))
