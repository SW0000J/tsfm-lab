"""Chronos-Bolt 래퍼."""

import numpy as np
import torch
from chronos import BaseChronosPipeline

from tsfm_lab.common.interface import ForecastRequest

# 크기별 가중치. 크기를 적지 않은 이름("chronos")은 DEFAULT를 뜻한다.
VARIANTS = {
    "tiny": "amazon/chronos-bolt-tiny",
    "mini": "amazon/chronos-bolt-mini",
    "small": "amazon/chronos-bolt-small",
    "base": "amazon/chronos-bolt-base",
}
DEFAULT = "small"


class ChronosForecaster:
    probabilistic = True
    kind = "tsfm"

    def __init__(self, variant: str = DEFAULT) -> None:
        self.name = "chronos" if variant == DEFAULT else f"chronos-{variant}"
        self.weights = VARIANTS[variant]
        self.pipeline = BaseChronosPipeline.from_pretrained(
            self.weights, device_map="cpu"
        )

    def raw_quantiles(self, request: ForecastRequest) -> np.ndarray:
        """모델이 낸 분위수를 그대로 [시계열, 분위수, 예측 길이] 모양으로 돌려준다."""
        inputs = [torch.tensor(c, dtype=torch.float32) for c in request.contexts]
        quantiles, _ = self.pipeline.predict_quantiles(
            inputs,
            prediction_length=request.horizon,
            quantile_levels=[float(q) for q in request.quantiles],
        )
        # [시계열, 예측 길이, 분위수] -> [시계열, 분위수, 예측 길이]
        return quantiles.permute(0, 2, 1).cpu().numpy()

    def predict(self, request: ForecastRequest) -> np.ndarray:
        pred = self.raw_quantiles(request)
        # Chronos-Bolt는 분위수마다 따로 값을 내서 낮은 분위수가 높은 분위수보다 큰 경우가
        # 있다. 시점마다 크기순으로 다시 늘어놓는다. 요청한 분위수가 오름차순일 때만 맞다.
        if np.all(np.diff(request.quantiles) > 0):
            pred = np.sort(pred, axis=1)
        return pred


def build(variant: str = DEFAULT) -> ChronosForecaster:
    return ChronosForecaster(variant)
