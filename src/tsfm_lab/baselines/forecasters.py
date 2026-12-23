"""비교 기준으로 쓰는 통계 예측 방법."""

from statistics import NormalDist

import numpy as np

from tsfm_lab.common.interface import ForecastRequest


def _residual_quantiles(
    point: np.ndarray, residual_std: float, quantiles: np.ndarray
) -> np.ndarray:
    """점 예측 주위에 정규분포를 가정해 분위수를 만든다. 폭은 예측 시점에 따라 넓어진다."""
    steps = np.sqrt(np.arange(1, len(point) + 1))
    z = np.array([NormalDist().inv_cdf(float(q)) for q in quantiles])
    return point[None, :] + z[:, None] * residual_std * steps[None, :]


class NaiveForecaster:
    """마지막 값(season=1) 또는 한 주기 전 값을 그대로 예측값으로 쓴다."""

    weights = ""
    probabilistic = True
    kind = "baseline"

    def __init__(self, name: str, seasonal: bool) -> None:
        self.name = name
        self.seasonal = seasonal

    def predict(self, request: ForecastRequest) -> np.ndarray:
        out = []
        for context in request.contexts:
            season = request.season if self.seasonal else 1
            if len(context) <= season:
                season = 1
            index = len(context) - season + (np.arange(request.horizon) % season)
            point = context[index]
            residual = context[season:] - context[:-season]
            std = float(np.std(residual)) if len(residual) else 0.0
            # 계절 예측의 오차는 주기를 한 번 넘길 때마다 커진다.
            steps = np.sqrt(np.arange(request.horizon) // season + 1)
            z = np.array([NormalDist().inv_cdf(float(q)) for q in request.quantiles])
            out.append(point[None, :] + z[:, None] * std * steps[None, :])
        return np.stack(out)


class StatsForecaster:
    """statsforecast의 자동 모형 선택. 시계열마다 따로 적합한다."""

    weights = ""
    probabilistic = True
    kind = "baseline"

    def __init__(self, name: str) -> None:
        self.name = name

    def _model(self, season: int, n: int):
        from statsforecast.models import AutoARIMA, AutoETS, AutoTheta

        # 계절 성분은 두 주기 이상 있어야 추정할 수 있다.
        season = season if n >= 2 * season else 1
        if self.name == "auto_ets":
            # ETS는 주기가 24를 넘으면 계절 성분을 다루지 못한다.
            return AutoETS(season_length=season if season <= 24 else 1)
        if self.name == "auto_theta":
            return AutoTheta(season_length=season)
        # 주기가 긴 계절 ARIMA는 CPU에서 시계열 하나에 몇 분씩 걸려 비계절로 적합한다.
        return AutoARIMA(season_length=season if season <= 24 else 1)

    def predict(self, request: ForecastRequest) -> np.ndarray:
        levels = sorted({round(abs(2 * float(q) - 1) * 100) for q in request.quantiles})
        levels = [lv for lv in levels if lv > 0]
        out = []
        for context in request.contexts:
            try:
                model = self._model(request.season, len(context))
                fc = model.forecast(
                    y=context.astype(np.float64), h=request.horizon, level=levels
                )
                rows = []
                for q in request.quantiles:
                    lv = round(abs(2 * float(q) - 1) * 100)
                    if lv == 0:
                        rows.append(fc["mean"])
                    else:
                        rows.append(fc[f"{'lo' if q < 0.5 else 'hi'}-{lv}"])
                pred = np.stack(rows)
                if not np.isfinite(pred).all():
                    raise ValueError("유한하지 않은 예측값")
            except Exception as error:  # noqa: BLE001 - 적합 실패는 기록하고 대체 예측을 쓴다
                print(f"  {self.name} 적합 실패, 마지막 값으로 대체: {error!r}")
                point = np.full(request.horizon, context[-1])
                std = float(np.std(np.diff(context))) if len(context) > 1 else 0.0
                pred = _residual_quantiles(point, std, request.quantiles)
            out.append(pred)
        return np.stack(out)


def build(name: str):
    if name == "seasonal_naive":
        return NaiveForecaster(name, seasonal=True)
    if name == "naive":
        return NaiveForecaster(name, seasonal=False)
    return StatsForecaster(name)
