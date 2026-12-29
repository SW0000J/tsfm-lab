"""Toto 2.0 래퍼. 모델이 낸 분위수를 그대로 쓴다."""

import numpy as np
import torch
from toto2 import Toto2Model

from tsfm_lab.common.interface import ForecastRequest

# 크기별 가중치. 크기를 적지 않은 이름("toto2")은 DEFAULT를 뜻한다.
VARIANTS = {
    "4m": "Datadog/Toto-2.0-4m",
    "22m": "Datadog/Toto-2.0-22m",
    "313m": "Datadog/Toto-2.0-313m",
    "1b": "Datadog/Toto-2.0-1B",
}
DEFAULT = "22m"
# 공식 GluonTS 연동 코드(Toto2GluonTSModelConfig)의 기본값과 같다.
# 관측값이 이 개수보다 적은 앞쪽 패치는 처음 몇 개 값으로 구한 통계로 정규화한다.
SCALER_FALLBACK_MIN_OBS = 8
# 예측값을 [입력의 최솟값 - K * 척도, 입력의 최댓값 + K * 척도] 안으로 자른다.
QUANTILE_REAL_CAP_K = 1e4


class Toto2Forecaster:
    probabilistic = True
    kind = "tsfm"
    multivariate = True

    def __init__(self, variant: str = DEFAULT) -> None:
        self.name = "toto2" if variant == DEFAULT else f"toto2-{variant}"
        self.weights = VARIANTS[variant]
        self.model = Toto2Model.from_pretrained(self.weights).eval()
        self.patch = self.model.config.patch_size
        self.knots = np.asarray(self.model.output_head.knots, dtype=np.float64)

    def predict(self, request: ForecastRequest) -> np.ndarray:
        # 모델은 정해진 분위수만 낸다. 그 사이의 분위수를 보간해 만들지 않는다.
        index = [int(np.argmin(np.abs(self.knots - q))) for q in request.quantiles]
        if not np.allclose(self.knots[index], request.quantiles):
            raise ValueError(f"Toto 2.0이 내지 않는 분위수: {request.quantiles}")

        count = len(request.contexts)
        extras = request.covariates
        variates = 1 + (extras[0].shape[0] if extras else 0)
        # 입력 길이는 패치 길이의 배수여야 한다. 모자라는 만큼 앞쪽을 채운다.
        longest = max(len(c) for c in request.contexts)
        length = -(-longest // self.patch) * self.patch
        # [시계열, 변수, 시점]. 첫 변수가 대상 변수, 나머지가 동반 변수다.
        target = torch.zeros(count, variates, length)
        observed = torch.zeros(count, variates, length, dtype=torch.bool)
        for i, context in enumerate(request.contexts):
            rows = context[None, :]
            if extras:
                rows = np.concatenate([rows, extras[i]], axis=0)
            target[i, :, length - len(context) :] = torch.from_numpy(
                rows.astype(np.float32)
            )
            observed[i, :, length - len(context) :] = True
        inputs = {
            "target": target,
            "target_mask": observed,
            # 번호가 같은 변수끼리 서로를 참고한다. 한 표본의 변수는 모두 같은 묶음이다.
            "series_ids": torch.zeros(count, variates, dtype=torch.long),
        }
        # 예측 길이를 한 번에 낸다(decode_block_size를 주지 않는다). 나눠서 내면 앞
        # 블록의 중앙값을 입력에 이어 붙여 다음 블록을 낸다.
        quantiles = self.model.forecast(
            inputs,
            horizon=request.horizon,
            # 채운 자리가 없으면 주의 연산의 마스크를 만들지 않는 빠른 경로를 쓴다.
            has_missing_values=not bool(observed.all()),
            scaler_fallback_min_obs=SCALER_FALLBACK_MIN_OBS,
            quantile_real_cap_k=QUANTILE_REAL_CAP_K,
        )
        # [분위수, 시계열, 변수, 예측 길이] -> 대상 변수의 [시계열, 분위수, 예측 길이]
        return quantiles[index, :, 0].permute(1, 0, 2).cpu().numpy()


def build(variant: str = DEFAULT) -> Toto2Forecaster:
    return Toto2Forecaster(variant)
