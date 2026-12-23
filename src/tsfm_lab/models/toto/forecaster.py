"""Toto 1.0 래퍼. 혼합 분포에서 뽑은 표본으로 분위수를 구한다."""

import numpy as np
import torch
from toto.data.util.dataset import MaskedTimeseries
from toto.inference.forecaster import TotoForecaster
from toto.model.toto import Toto

from tsfm_lab.common.interface import ForecastRequest

WEIGHTS = "Datadog/Toto-Open-Base-1.0"
# Moirai 래퍼와 같은 표본 수를 쓴다. 논문의 평가 설정은 256개다.
NUM_SAMPLES = 100


class TotoForecasterWrapper:
    name = "toto"
    weights = WEIGHTS
    probabilistic = True
    kind = "tsfm"

    def __init__(self) -> None:
        self.model = Toto.from_pretrained(WEIGHTS).eval()
        self.forecaster = TotoForecaster(self.model.model)
        # 표본으로 분위수를 구하므로 난수를 고정해야 결과가 다시 나온다.
        torch.manual_seed(0)

    def predict(self, request: ForecastRequest) -> np.ndarray:
        count = len(request.contexts)
        length = max(len(c) for c in request.contexts)
        # [시계열, 변수 1개, 시점]. 변수를 하나씩 따로 넣는다.
        series = torch.zeros(count, 1, length)
        valid = torch.zeros(count, 1, length, dtype=torch.bool)
        # 짧은 시계열은 앞쪽을 채우고, 채운 자리임을 모델에 알린다.
        for i, context in enumerate(request.contexts):
            series[i, 0, length - len(context) :] = torch.from_numpy(
                context.astype(np.float32)
            )
            valid[i, 0, length - len(context) :] = True
        inputs = MaskedTimeseries(
            series=series,
            padding_mask=valid,
            id_mask=torch.zeros_like(series),
            # 시각 정보는 API가 요구하지만 이 가중치는 쓰지 않는다.
            timestamp_seconds=torch.zeros_like(series),
            time_interval_seconds=torch.ones(count, 1),
        )
        with torch.no_grad():
            forecast = self.forecaster.forecast(
                inputs,
                prediction_length=request.horizon,
                num_samples=NUM_SAMPLES,
                samples_per_batch=NUM_SAMPLES,
            )
        # [시계열, 변수, 예측 길이, 표본] -> 표본의 분위수 [분위수, 시계열, 예측 길이]
        samples = forecast.samples[:, 0].cpu().numpy()
        quantiles = np.quantile(samples, request.quantiles, axis=-1)
        return quantiles.transpose(1, 0, 2)


def build() -> TotoForecasterWrapper:
    return TotoForecasterWrapper()
