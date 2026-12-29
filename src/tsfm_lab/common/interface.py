"""모든 모델과 베이스라인이 따르는 공통 예측 인터페이스."""

import importlib
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ForecastRequest:
    """같은 주기, 같은 예측 길이의 시계열 묶음에 대한 예측 요청."""

    # 시계열마다 과거 값. 결측값 없음. 길이는 서로 다를 수 있다.
    contexts: list[np.ndarray]
    horizon: int
    freq: str  # 예: "5T"
    season: int  # 한 주기의 길이
    quantiles: np.ndarray
    # 다변량 입력일 때만 준다. 시계열마다 [동반 변수, 과거 길이]이고, 과거 길이와 변수의
    # 수는 한 요청 안에서 같다. `multivariate`가 True인 예측기만 받는다.
    covariates: list[np.ndarray] | None = None


class Forecaster(Protocol):
    name: str
    # 저장소에 기록할 가중치 이름. 베이스라인은 빈 문자열.
    weights: str
    # False면 점 예측만 낸다. 확률 예측 지표에서 뺀다.
    probabilistic: bool
    # "tsfm"이면 context_length, "baseline"이면 baseline_context_length를 받는다.
    kind: str
    # True면 같은 묶음의 다른 변수를 함께 받을 수 있다. 없는 예측기는 False로 본다.
    multivariate: bool

    def predict(self, request: ForecastRequest) -> np.ndarray:
        """예측을 [시계열, 분위수, 예측 길이] 모양으로 돌려준다.

        점 예측만 내는 모델은 모든 분위수 자리에 같은 값을 넣는다.
        """
        ...


BASELINES = {"seasonal_naive", "naive", "auto_ets", "auto_theta", "auto_arima"}


def split_name(name: str) -> tuple[str, str | None]:
    """방법 이름을 모델 계열과 가중치 크기로 나눈다. "moirai-base" -> ("moirai", "base").

    크기를 적지 않은 이름("moirai")은 그 래퍼의 기본 크기를 뜻한다.
    """
    family, _, variant = name.partition("-")
    return family, variant or None


def build_forecaster(name: str, seed: int | None = None) -> Forecaster:
    """이름으로 예측기를 만든다. 모델 패키지는 이때 처음 불러온다.

    seed는 표본을 뽑는 모델의 난수 시드를 바꿀 때만 준다. 받지 않는 모델에 주면 오류가 난다.
    """
    if name in BASELINES:
        module = importlib.import_module("tsfm_lab.baselines.forecasters")
        return module.build(name)
    family, variant = split_name(name)
    module = importlib.import_module(f"tsfm_lab.models.{family}.forecaster")
    options = {}
    if variant is not None:
        options["variant"] = variant
    if seed is not None:
        options["seed"] = seed
    return module.build(**options)


def point_to_quantiles(point: np.ndarray, n_quantiles: int) -> np.ndarray:
    """[시계열, 예측 길이] 점 예측을 모든 분위수 자리에 복사한다."""
    return np.repeat(point[:, None, :], n_quantiles, axis=1)
