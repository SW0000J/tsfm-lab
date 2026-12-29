"""Toto 1.0 래퍼. 혼합 분포에서 뽑은 표본으로 분위수를 구한다."""

from dataclasses import replace

import numpy as np
import torch
from toto.data.util.dataset import MaskedTimeseries
from toto.inference.forecaster import TotoForecaster
from toto.model.toto import Toto

from tsfm_lab.common.interface import ForecastRequest

WEIGHTS = "Datadog/Toto-Open-Base-1.0"
# Moirai 래퍼와 같은 표본 수를 쓴다. 논문의 평가 설정은 256개다.
NUM_SAMPLES = 100
# 다변량 입력에서 한 번에 넣는 변수(시계열 × 변수)의 최대 개수.
MAX_VARIATES = 32


class TotoForecasterWrapper:
    name = "toto"
    weights = WEIGHTS
    probabilistic = True
    kind = "tsfm"
    multivariate = True

    def __init__(self, seed: int = 0) -> None:
        self.model = Toto.from_pretrained(WEIGHTS).eval()
        self.forecaster = TotoForecaster(self.model.model)
        # 표본으로 분위수를 구하므로 난수를 고정해야 결과가 다시 나온다.
        torch.manual_seed(seed)

    def predict(self, request: ForecastRequest) -> np.ndarray:
        count = len(request.contexts)
        length = max(len(c) for c in request.contexts)
        extras = request.covariates
        variates = 1 + (extras[0].shape[0] if extras else 0)
        # 변수를 여럿 넣으면 메모리가 변수 수만큼 더 든다(8개 변수, 32개 시계열에서 20GB
        # 이상). 한 번에 넣는 변수의 합이 MAX_VARIATES를 넘지 않게 나눠 예측한다.
        step = max(1, MAX_VARIATES // variates)
        if extras and count > step:
            parts = [
                self.predict(
                    replace(
                        request,
                        contexts=request.contexts[at : at + step],
                        covariates=extras[at : at + step],
                    )
                )
                for at in range(0, count, step)
            ]
            return np.concatenate(parts, axis=0)
        # [시계열, 변수, 시점]. 첫 변수가 대상 변수, 나머지가 동반 변수다.
        # 동반 변수를 주지 않으면 변수를 하나씩 따로 넣는 것과 같다.
        series = torch.zeros(count, variates, length)
        valid = torch.zeros(count, variates, length, dtype=torch.bool)
        # 짧은 시계열은 앞쪽을 채우고, 채운 자리임을 모델에 알린다.
        for i, context in enumerate(request.contexts):
            rows = context[None, :]
            if extras:
                rows = np.concatenate([rows, extras[i]], axis=0)
            series[i, :, length - len(context) :] = torch.from_numpy(
                rows.astype(np.float32)
            )
            valid[i, :, length - len(context) :] = True
        inputs = MaskedTimeseries(
            series=series,
            padding_mask=valid,
            # 값이 같은 변수끼리 서로를 참고한다. 한 표본의 변수는 모두 같은 묶음이다.
            id_mask=torch.zeros_like(series),
            # 시각 정보는 API가 요구하지만 이 가중치는 쓰지 않는다.
            timestamp_seconds=torch.zeros_like(series),
            time_interval_seconds=torch.ones(count, variates),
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


def build(seed: int = 0) -> TotoForecasterWrapper:
    return TotoForecasterWrapper(seed)
