"""Moirai 1.1 래퍼."""

import numpy as np
import torch
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

from tsfm_lab.common.interface import ForecastRequest

# 크기별 가중치. 크기를 적지 않은 이름("moirai")은 DEFAULT를 뜻한다.
VARIANTS = {
    "small": "Salesforce/moirai-1.1-R-small",
    "base": "Salesforce/moirai-1.1-R-base",
    "large": "Salesforce/moirai-1.1-R-large",
}
DEFAULT = "small"
NUM_SAMPLES = 100
# 패치 크기를 자동으로 고르게 하면("auto") 과거의 마지막 구간을 검증에 써서
# 입력 길이 + 예측 길이만큼의 과거가 필요하다. 다른 모델과 같은 입력 길이를 주기
# 위해 GIFT-Eval의 공식 Moirai 평가와 같은 고정 값을 쓴다.
PATCH_SIZE = 32


class MoiraiForecaster:
    probabilistic = True
    kind = "tsfm"

    def __init__(self, variant: str = DEFAULT, seed: int = 0) -> None:
        self.name = "moirai" if variant == DEFAULT else f"moirai-{variant}"
        self.weights = VARIANTS[variant]
        self.module = MoiraiModule.from_pretrained(self.weights)
        self.models: dict[tuple[int, int], MoiraiForecast] = {}
        # 표본으로 분위수를 구하므로 난수를 고정해야 결과가 다시 나온다.
        torch.manual_seed(seed)

    def _model(self, context: int, horizon: int) -> MoiraiForecast:
        key = (context, horizon)
        if key not in self.models:
            self.models[key] = MoiraiForecast(
                module=self.module,
                prediction_length=horizon,
                context_length=context,
                patch_size=PATCH_SIZE,
                num_samples=NUM_SAMPLES,
                target_dim=1,
                feat_dynamic_real_dim=0,
                past_feat_dynamic_real_dim=0,
            ).eval()
        return self.models[key]

    def predict(self, request: ForecastRequest) -> np.ndarray:
        length = max(len(c) for c in request.contexts)
        target = torch.zeros(len(request.contexts), length, 1)
        is_pad = torch.ones(len(request.contexts), length, dtype=torch.bool)
        # 짧은 시계열은 앞쪽을 채우고, 채운 자리임을 모델에 알린다.
        for i, context in enumerate(request.contexts):
            target[i, length - len(context) :, 0] = torch.from_numpy(
                context.astype(np.float32)
            )
            is_pad[i, length - len(context) :] = False
        with torch.no_grad():
            samples = self._model(length, request.horizon)(
                past_target=target,
                past_observed_target=~is_pad.unsqueeze(-1),
                past_is_pad=is_pad,
            )
        # [시계열, 표본, 예측 길이] -> 표본의 분위수 [분위수, 시계열, 예측 길이]
        quantiles = np.quantile(samples.cpu().numpy(), request.quantiles, axis=1)
        return quantiles.transpose(1, 0, 2)


def build(variant: str = DEFAULT, seed: int = 0) -> MoiraiForecaster:
    return MoiraiForecaster(variant, seed)
