"""규칙이 분명한 합성 시계열을 예측기에 넣고 결과를 JSON으로 출력한다.

`test_wrappers.py`가 모델 전용 환경의 Python으로 이 파일을 실행한다. 모델 패키지는
공통 환경에 없으므로 시험 프로세스 안에서 직접 불러올 수 없다.

실행: .venv-chronos/Scripts/python.exe tests/wrapper_check.py chronos
"""

import json
import sys

import numpy as np

from tsfm_lab.common.interface import ForecastRequest, build_forecaster

CONTEXT = 512
HORIZON = 48
SEASON = 24
AMPLITUDE = 3.0
NOISE_STD = 0.5
QUANTILES = np.round(np.arange(0.1, 1.0, 0.1), 1)


def make_cases() -> dict[str, np.ndarray]:
    """과거 512개와 정답 48개를 이어 붙인 시계열. 난수는 고정한다."""
    rng = np.random.default_rng(0)
    t = np.arange(CONTEXT + HORIZON)
    wave = AMPLITUDE * np.sin(2 * np.pi * t / SEASON)
    return {
        "sine": 10 + wave,
        "sine_trend": 10 + 0.02 * t + wave,
        "sine_noise": 10 + wave + rng.normal(0, NOISE_STD, len(t)),
        "two_seasons": 10 + wave + 2 * np.sin(2 * np.pi * t / (7 * SEASON)),
    }


def main() -> None:
    cases = make_cases()
    forecaster = build_forecaster(sys.argv[1])
    request = ForecastRequest(
        contexts=[v[:CONTEXT].astype(np.float64) for v in cases.values()],
        horizon=HORIZON,
        freq="H",
        season=SEASON,
        quantiles=QUANTILES,
    )
    pred = np.asarray(forecaster.predict(request))
    median = int(np.argmin(np.abs(QUANTILES - 0.5)))
    result = {
        "shape": list(pred.shape),
        "finite": bool(np.isfinite(pred).all()),
        # 분위수가 낮은 것부터 높은 것까지 순서대로인지. 계산 오차만큼은 허용한다.
        "ordered": bool((np.diff(pred, axis=1) >= -1e-4).all()),
        "probabilistic": bool(forecaster.probabilistic),
        "mae": {},
        "coverage": {},
    }
    for (label, values), forecast in zip(cases.items(), pred, strict=True):
        target = values[CONTEXT:]
        result["mae"][label] = float(np.mean(np.abs(target - forecast[median])))
        inside = (target >= forecast[0]) & (target <= forecast[-1])
        result["coverage"][label] = float(np.mean(inside))
    # 모델 패키지가 표준 출력에 다른 글을 찍을 수 있어 표시를 붙인다.
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
