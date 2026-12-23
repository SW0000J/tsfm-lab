"""Chronos-Bolt 래퍼."""

import numpy as np
import torch
from chronos import BaseChronosPipeline

from tsfm_lab.common.interface import ForecastRequest

WEIGHTS = "amazon/chronos-bolt-small"


class ChronosForecaster:
    name = "chronos"
    weights = WEIGHTS
    probabilistic = True
    kind = "tsfm"

    def __init__(self) -> None:
        self.pipeline = BaseChronosPipeline.from_pretrained(WEIGHTS, device_map="cpu")

    def predict(self, request: ForecastRequest) -> np.ndarray:
        inputs = [torch.tensor(c, dtype=torch.float32) for c in request.contexts]
        quantiles, _ = self.pipeline.predict_quantiles(
            inputs,
            prediction_length=request.horizon,
            quantile_levels=[float(q) for q in request.quantiles],
        )
        # [시계열, 예측 길이, 분위수] -> [시계열, 분위수, 예측 길이]
        return quantiles.permute(0, 2, 1).cpu().numpy()


def build() -> ChronosForecaster:
    return ChronosForecaster()
