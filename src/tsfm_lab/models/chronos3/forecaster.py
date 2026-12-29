"""Chronos-3 래퍼. 모델이 낸 분위수를 그대로 쓴다."""

import numpy as np
from chronos import Chronos3Pipeline

from tsfm_lab.common.interface import ForecastRequest

# 크기별 가중치. 크기를 적지 않은 이름("chronos3")은 DEFAULT를 뜻한다.
VARIANTS = {
    "tiny": "amazon/chronos-3-tiny",
    "mini": "amazon/chronos-3-mini",
    "small": "amazon/chronos-3-small",
    "base": "amazon/chronos-3-base",
    "large": "amazon/chronos-3-large",
}
DEFAULT = "small"


class Chronos3Forecaster:
    probabilistic = True
    kind = "tsfm"
    multivariate = True

    def __init__(self, variant: str = DEFAULT) -> None:
        self.name = "chronos3" if variant == DEFAULT else f"chronos3-{variant}"
        self.weights = VARIANTS[variant]
        self.pipeline = Chronos3Pipeline.from_pretrained(self.weights, device_map="cpu")

    def predict(self, request: ForecastRequest) -> np.ndarray:
        extras = request.covariates
        inputs = []
        for i, context in enumerate(request.contexts):
            item = {"target": context.astype(np.float32)}
            if extras is not None and len(extras[i]):
                # 동반 변수는 과거 값만 아는 공변량으로 넣는다. 예측은 대상 변수만 받는다.
                item["past_covariates"] = {
                    f"v{k}": row.astype(np.float32) for k, row in enumerate(extras[i])
                }
            inputs.append(item)
        quantiles, _ = self.pipeline.predict_quantiles(
            inputs,
            prediction_length=request.horizon,
            quantile_levels=[float(q) for q in request.quantiles],
            # 기본값(True)은 한 배치의 시계열이 서로를 참조한다. 이 저장소는 같은 시계열의
            # 평가 구간 여러 개를 한 배치에 넣으므로, 뒤쪽 구간의 과거에 앞쪽 구간의 정답이
            # 들어 있다. 서로 참조하지 못하게 꺼서 시계열(과 그 동반 변수)마다 따로 예측한다.
            cross_learning=False,
        )
        # 시계열마다 [변수 1개, 예측 길이, 분위수] -> [시계열, 분위수, 예측 길이]
        stacked = np.stack([q[0].cpu().numpy() for q in quantiles])
        return stacked.transpose(0, 2, 1)


def build(variant: str = DEFAULT) -> Chronos3Forecaster:
    return Chronos3Forecaster(variant)
