"""TTM(Tiny Time Mixers) r2 래퍼. 점 예측만 낸다."""

import numpy as np
import torch
from tsfm_public import TinyTimeMixerForPrediction
from tsfm_public.toolkit.get_model import get_model

from tsfm_lab.common.interface import ForecastRequest, point_to_quantiles

WEIGHTS = "ibm-granite/granite-timeseries-ttm-r2"  # revision main (512-96-r2)
CONTEXT = 512
# 입력 길이는 가중치마다 고정이다. 더 긴 입력은 그 길이로 학습한 다른 가중치(리비전)를 쓴다.
# 입력 길이를 바꾸면 가중치도 함께 바뀐다는 뜻이다.
LONGER = {1024: "1024-96-r2", 1536: "1536-96-r2"}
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
        self.longer: dict[int, TinyTimeMixerForPrediction] = {}

    def _model(self, available: int) -> tuple[int, torch.nn.Module]:
        """받은 과거 길이로 쓸 수 있는 가장 긴 입력 길이와 그 가중치."""
        fitting = [length for length in LONGER if length <= available]
        if not fitting:
            return CONTEXT, self.model
        length = max(fitting)
        if length not in self.longer:
            self.longer[length] = TinyTimeMixerForPrediction.from_pretrained(
                WEIGHTS, revision=LONGER[length]
            ).eval()
        return length, self.longer[length]

    def predict(self, request: ForecastRequest) -> np.ndarray:
        if request.horizon > MODEL_HORIZON:
            raise ValueError(f"TTM 가중치의 예측 길이 {MODEL_HORIZON}을 넘음")
        size, model = self._model(max(len(c) for c in request.contexts))
        batch = np.zeros((len(request.contexts), size), dtype=np.float32)
        for i, context in enumerate(request.contexts):
            context = context[-size:]
            # TTM은 입력 길이가 고정이다. 짧으면 앞쪽을 첫 값으로 채운다.
            batch[i] = np.concatenate(
                [np.full(size - len(context), context[0]), context]
            )
        # TTM은 표준화한 입력을 기대한다. 시계열마다 표준화하고 예측값을 되돌린다.
        mean = batch.mean(axis=1, keepdims=True)
        std = batch.std(axis=1, keepdims=True)
        std[std < 1e-8] = 1.0
        scaled = torch.from_numpy((batch - mean) / std).unsqueeze(-1)
        with torch.no_grad():
            out = model(past_values=scaled).prediction_outputs
        point = out[:, : request.horizon, 0].cpu().numpy() * std + mean
        return point_to_quantiles(point, len(request.quantiles))


def build() -> TTMForecaster:
    return TTMForecaster()
