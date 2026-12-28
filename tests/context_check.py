"""긴 입력을 넣었을 때 모델이 그 길이를 실제로 쓰는지 확인한다.

같은 시계열에서 가장 오래된 절반만 값을 바꿔 두 번 예측한다. 예측이 똑같으면 모델이
앞쪽을 잘라 버린 것이고, 그 길이의 결과는 더 짧은 입력의 결과와 구분되지 않는다.

실행: .venv-chronos/Scripts/python.exe tests/context_check.py chronos 1024 2048
"""

import json
import sys

import numpy as np

from tsfm_lab.common.interface import ForecastRequest, build_forecaster

HORIZON = 48
SEASON = 24
QUANTILES = np.round(np.arange(0.1, 1.0, 0.1), 1)


def reseed() -> None:
    """표본을 뽑는 모델은 호출마다 난수가 달라진다. 두 예측의 난수를 같게 맞춘다."""
    try:
        import torch

        torch.manual_seed(0)
    except ImportError:
        pass


def main() -> None:
    forecaster = build_forecaster(sys.argv[1])
    rng = np.random.default_rng(0)
    result = {}
    for length in (int(v) for v in sys.argv[2:]):
        t = np.arange(length)
        series = 10 + 3 * np.sin(2 * np.pi * t / SEASON) + rng.normal(0, 0.3, length)
        changed = series.copy()
        # 가장 오래된 절반의 수준과 진폭을 바꾼다. 최근 절반은 그대로다.
        half = length // 2
        changed[:half] = 20 + 6 * np.sin(2 * np.pi * t[:half] / (3 * SEASON))
        medians = []
        for values in (series, changed):
            reseed()
            request = ForecastRequest(
                contexts=[values.astype(np.float64)],
                horizon=HORIZON,
                freq="H",
                season=SEASON,
                quantiles=QUANTILES,
            )
            medians.append(np.asarray(forecaster.predict(request))[0, 4])
        result[str(length)] = float(np.max(np.abs(medians[0] - medians[1])))
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
