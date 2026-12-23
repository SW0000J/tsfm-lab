"""TimesFM 2.5 래퍼."""

import numpy as np
import timesfm

from tsfm_lab.common.interface import ForecastRequest

WEIGHTS = "google/timesfm-2.5-200m-pytorch"
# 모델이 내는 분위수. 출력의 0번은 평균이고 1~9번이 이 분위수다.
MODEL_QUANTILES = np.round(np.arange(0.1, 1.0, 0.1), 1)


class TimesFMForecaster:
    name = "timesfm"
    weights = WEIGHTS
    probabilistic = True
    kind = "tsfm"

    def __init__(self) -> None:
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(WEIGHTS)
        self.compiled: tuple[int, int] | None = None

    def _compile(self, context: int, horizon: int) -> None:
        if self.compiled == (context, horizon):
            return
        self.model.compile(
            timesfm.ForecastConfig(
                max_context=context,
                max_horizon=horizon,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                fix_quantile_crossing=True,
            )
        )
        self.compiled = (context, horizon)

    def predict(self, request: ForecastRequest) -> np.ndarray:
        self._compile(max(len(c) for c in request.contexts), request.horizon)
        _, quantiles = self.model.forecast(
            horizon=request.horizon,
            inputs=[c.astype(np.float32) for c in request.contexts],
        )
        quantiles = np.asarray(quantiles)[:, : request.horizon, 1:]
        index = [int(np.argmin(np.abs(MODEL_QUANTILES - q))) for q in request.quantiles]
        return quantiles[:, :, index].transpose(0, 2, 1)


def build() -> TimesFMForecaster:
    return TimesFMForecaster()
