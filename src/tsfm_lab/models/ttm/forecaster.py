"""TTM(Tiny Time Mixers) r2 래퍼. 점 예측만 낸다."""

import numpy as np
import torch
from tsfm_public.toolkit.get_model import get_model

from tsfm_lab.common.interface import ForecastRequest, point_to_quantiles

WEIGHTS = "ibm-granite/granite-timeseries-ttm-r2"  # revision main (512-96-r2)
CONTEXT = 512
# 예측 길이 96용 가중치 하나만 쓰고 앞부분을 잘라 쓴다. 예측 길이에 맞는 가중치를
# 자동으로 고르게 하면 주기 입력(freq_token)이 필요한 다른 가중치가 섞인다.
MODEL_HORIZON = 96


class TTMForecaster:
    name = "ttm"
    weights = WEIGHTS
    probabilistic = False
    kind = "tsfm"

    def __init__(self) -> None:
        self.model = get_model(
            WEIGHTS, context_length=CONTEXT, prediction_length=MODEL_HORIZON
        ).eval()

    def predict(self, request: ForecastRequest) -> np.ndarray:
        if request.horizon > MODEL_HORIZON:
            raise ValueError(f"TTM 가중치의 예측 길이 {MODEL_HORIZON}을 넘음")
        batch = np.zeros((len(request.contexts), CONTEXT), dtype=np.float32)
        for i, context in enumerate(request.contexts):
            context = context[-CONTEXT:]
            # TTM은 입력 길이가 고정이다. 짧으면 앞쪽을 첫 값으로 채운다.
            batch[i] = np.concatenate(
                [np.full(CONTEXT - len(context), context[0]), context]
            )
        # TTM은 표준화한 입력을 기대한다. 시계열마다 표준화하고 예측값을 되돌린다.
        mean = batch.mean(axis=1, keepdims=True)
        std = batch.std(axis=1, keepdims=True)
        std[std < 1e-8] = 1.0
        scaled = torch.from_numpy((batch - mean) / std).unsqueeze(-1)
        with torch.no_grad():
            out = self.model(past_values=scaled).prediction_outputs
        point = out[:, : request.horizon, 0].cpu().numpy() * std + mean
        return point_to_quantiles(point, len(request.quantiles))


def build() -> TTMForecaster:
    return TTMForecaster()
