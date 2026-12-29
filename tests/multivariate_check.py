"""다변량 입력을 받는 래퍼가 동반 변수를 실제로 쓰는지 확인한다.

대상 변수가 동반 변수를 48개 시점 뒤에 그대로 따라가는 시계열을 만든다. 예측할 48개
시점의 정답이 동반 변수의 마지막 48개 값에 들어 있으므로, 동반 변수를 쓰는 모델은
대상 변수만 볼 때보다 잘 맞힐 수 있다. 사전학습 모델이 이 관계를 쓰는지는 정해져 있지
않아, 오차는 기록만 하고 통과 조건은 예측이 달라지는지에만 둔다.

실행: .venv-moirai/Scripts/python.exe tests/multivariate_check.py moirai
"""

import json
import sys

import numpy as np

from tsfm_lab.common.interface import ForecastRequest, build_forecaster

CONTEXT = 512
HORIZON = 48
LAG = 48
SERIES = 8
QUANTILES = np.round(np.arange(0.1, 1.0, 0.1), 1)


def smooth_walk(rng: np.random.Generator, length: int) -> np.ndarray:
    """주기가 없는 느린 변동. 과거만으로는 다음 값을 맞히기 어렵다."""
    steps = rng.normal(0, 1, length + 20)
    walk = np.cumsum(steps)
    return 10 + np.convolve(walk, np.ones(20) / 20, mode="valid")[:length]


def reseed() -> None:
    import torch

    torch.manual_seed(0)


def main() -> None:
    forecaster = build_forecaster(sys.argv[1])
    rng = np.random.default_rng(0)
    total = CONTEXT + HORIZON
    leaders = [smooth_walk(rng, total + LAG) for _ in range(SERIES)]
    others = [smooth_walk(rng, total + LAG) for _ in range(SERIES)]
    # 대상 변수의 시점 t는 동반 변수의 시점 t - LAG와 같다.
    targets = [leader[:total] for leader in leaders]
    companions = [leader[LAG : LAG + total] for leader in leaders]
    unrelated = [other[LAG : LAG + total] for other in others]

    def run(covariates: list[np.ndarray] | None) -> np.ndarray:
        reseed()
        request = ForecastRequest(
            contexts=[t[:CONTEXT].astype(np.float64) for t in targets],
            horizon=HORIZON,
            freq="H",
            season=24,
            quantiles=QUANTILES,
            covariates=covariates,
        )
        return np.asarray(forecaster.predict(request))

    def past(rows: list[np.ndarray]) -> list[np.ndarray]:
        return [row[None, :CONTEXT].astype(np.float64) for row in rows]

    truth = np.stack([t[CONTEXT:] for t in targets])
    alone = run(None)
    related = run(past(companions))
    shuffled = run(past(unrelated))

    def mae(pred: np.ndarray) -> float:
        return float(np.mean(np.abs(pred[:, 4] - truth)))

    result = {
        "shape": list(related.shape),
        "finite": bool(np.isfinite(related).all()),
        "mae_alone": mae(alone),
        "mae_related": mae(related),
        "mae_unrelated": mae(shuffled),
        "change_from_alone": float(np.max(np.abs(related[:, 4] - alone[:, 4]))),
        "change_between_companions": float(
            np.max(np.abs(related[:, 4] - shuffled[:, 4]))
        ),
    }
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
