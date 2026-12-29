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
    multivariate = True

    def __init__(self, variant: str = DEFAULT, seed: int = 0) -> None:
        self.name = "moirai" if variant == DEFAULT else f"moirai-{variant}"
        self.weights = VARIANTS[variant]
        self.module = MoiraiModule.from_pretrained(self.weights)
        self.models: dict[tuple[int, int, int], MoiraiForecast] = {}
        # 표본으로 분위수를 구하므로 난수를 고정해야 결과가 다시 나온다.
        torch.manual_seed(seed)

    def _model(self, context: int, horizon: int, variates: int = 1) -> MoiraiForecast:
        key = (context, horizon, variates)
        if key not in self.models:
            self.models[key] = MoiraiForecast(
                module=self.module,
                prediction_length=horizon,
                context_length=context,
                patch_size=PATCH_SIZE,
                num_samples=NUM_SAMPLES,
                # 동반 변수는 대상 변수와 함께 예측하는 변수로 넣는다. uni2ts에서
                # 여러 변수를 한 번에 넣는 공식 경로다.
                target_dim=variates,
                feat_dynamic_real_dim=0,
                past_feat_dynamic_real_dim=0,
            ).eval()
        return self.models[key]

    def predict(self, request: ForecastRequest) -> np.ndarray:
        length = max(len(c) for c in request.contexts)
        extras = request.covariates
        variates = 1 + (extras[0].shape[0] if extras else 0)
        target = torch.zeros(len(request.contexts), length, variates)
        is_pad = torch.ones(len(request.contexts), length, dtype=torch.bool)
        # 짧은 시계열은 앞쪽을 채우고, 채운 자리임을 모델에 알린다.
        for i, context in enumerate(request.contexts):
            rows = context[None, :]
            if extras:
                # 첫 변수가 대상 변수, 나머지가 동반 변수다.
                rows = np.concatenate([rows, extras[i]], axis=0)
            target[i, length - len(context) :, :] = torch.from_numpy(
                rows.T.astype(np.float32)
            )
            is_pad[i, length - len(context) :] = False
        with torch.no_grad():
            samples = self._model(length, request.horizon, variates)(
                past_target=target,
                past_observed_target=(~is_pad).unsqueeze(-1).expand(-1, -1, variates),
                past_is_pad=is_pad,
            )
        samples = samples.cpu().numpy()
        if samples.ndim == 4:
            # [시계열, 표본, 예측 길이, 변수]에서 대상 변수만 남긴다.
            samples = samples[..., 0]
        # [시계열, 표본, 예측 길이] -> 표본의 분위수 [분위수, 시계열, 예측 길이]
        quantiles = np.quantile(samples, request.quantiles, axis=1)
        return quantiles.transpose(1, 0, 2)


def build(variant: str = DEFAULT, seed: int = 0) -> MoiraiForecaster:
    return MoiraiForecaster(variant, seed)
