"""예측 래퍼가 정상인지 규칙이 분명한 합성 시계열로 확인한다.

지표 표의 점수가 낮을 때 원인이 데이터인지 래퍼의 버그인지 가르기 위한 시험이다.
사인 곡선처럼 답이 정해진 입력을 틀리면 래퍼(축 순서, 정규화 되돌리기, 입력 채우기)에
문제가 있는 것이다.

모델을 불러오므로 느리다. 기본 실행에서는 빠지고 아래 명령으로 돌린다.
모델 전용 환경(`.venv-<모델>`)이 없는 모델은 건너뛴다.

실행: uv run pytest -m wrappers
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tsfm_lab.common.data import load_yaml
from tsfm_lab.common.interface import ForecastRequest, build_forecaster, split_name

sys.path.insert(0, str(Path(__file__).parent))
import wrapper_check as check  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_yaml("experiment.yaml")
# 메인 결과의 모델과, 크기만 다른 가중치를 모두 시험한다.
MODELS = list(
    dict.fromkeys(
        [*CONFIG["models"], *(m for v in CONFIG["size_variants"].values() for m in v)]
    )
)
CASES = ["sine", "sine_trend", "sine_noise", "two_seasons"]

# 평균 절대 오차의 상한. 시계열의 진폭은 3이다.
# 규칙만 있는 입력은 진폭의 10% 안으로 맞혀야 한다.
CLEAN_LIMIT = 0.1 * check.AMPLITUDE
# 잡음을 더한 입력은 잡음의 평균 크기(표준편차 0.5일 때 약 0.40)보다 잘 맞힐 수 없다.
# 그 1.5배를 상한으로 둔다.
NOISE_LIMIT = 1.5 * check.NOISE_STD * np.sqrt(2 / np.pi)
# 추세와 두 주기까지 맞히는 것을 확인한 모델. Moirai 1.1-R small과 TTM r2는 이 두 입력의
# 오차가 1.0 ~ 1.4다. 2026-12-28에 공식 예측 경로, 다른 설정, 다른 가중치와 비교해
# 래퍼가 아니라 모델의 특성임을 확인했으므로 두 모델에는 이 조건을 걸지 않는다.
# 비교한 수치는 두 모델의 README "합성 시계열 점검"에 있다.
HANDLES_TREND = {"chronos", "timesfm", "toto", "toto2", "chronos3"}


def python_of(model: str) -> Path | None:
    """모델 전용 환경의 Python. 환경이 없으면 None."""
    for relative in ("Scripts/python.exe", "bin/python"):
        path = ROOT / f".venv-{split_name(model)[0]}" / relative
        if path.exists():
            return path
    return None


@pytest.fixture(scope="module", params=MODELS)
def outcome(request) -> tuple[str, dict]:
    model = request.param
    python = python_of(model)
    if python is None:
        pytest.skip(f".venv-{split_name(model)[0]} 환경이 없음")
    done = subprocess.run(
        [str(python), str(ROOT / "tests" / "wrapper_check.py"), model],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=ROOT,
        timeout=1800,
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, f"{model} 실행 실패:\n{done.stderr[-2000:]}"
    return model, json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.wrappers
def test_output_format(outcome):
    model, result = outcome
    assert result["shape"] == [len(CASES), len(check.QUANTILES), check.HORIZON], model
    assert result["finite"], f"{model}: 예측값에 NaN이나 무한대가 있음"


@pytest.mark.wrappers
def test_quantiles_are_ordered(outcome):
    """Chronos-Bolt는 분위수를 따로따로 내서 순서가 뒤집힐 수 있다. 래퍼가 정렬한다."""
    model, result = outcome
    assert result["ordered"], f"{model}: 분위수의 순서가 뒤집힌 곳이 있음"


@pytest.mark.wrappers
def test_pure_sine_is_followed(outcome):
    model, result = outcome
    assert result["mae"]["sine"] < CLEAN_LIMIT, model


@pytest.mark.wrappers
def test_noise_error_stays_near_noise_level(outcome):
    model, result = outcome
    assert result["mae"]["sine_noise"] < NOISE_LIMIT, model


@pytest.mark.wrappers
def test_trend_and_two_seasons_are_followed(outcome):
    model, result = outcome
    # 크기만 다른 가중치는 같은 계열의 조건을 따른다.
    if split_name(model)[0] not in HANDLES_TREND:
        pytest.skip(f"{model}: 이 입력의 오차가 큰 것이 모델의 특성으로 확인된 모델")
    assert result["mae"]["sine_trend"] < CLEAN_LIMIT, model
    assert result["mae"]["two_seasons"] < CLEAN_LIMIT, model


@pytest.mark.wrappers
def test_interval_contains_noisy_target(outcome):
    """잡음이 있는 입력에서 80% 구간이 실제 값을 절반 이상 담아야 한다."""
    model, result = outcome
    if not result["probabilistic"]:
        pytest.skip(f"{model}: 점 예측만 내는 모델")
    assert result["coverage"]["sine_noise"] >= 0.5, model


# 입력 길이를 바꿔 실행하는 모델과 그 길이. 통계 베이스라인은 전용 환경이 없어 뺀다.
CONTEXTS = {
    m: v for m, v in CONFIG.get("context_variants", {}).items() if m in CONFIG["models"]
}


@pytest.mark.wrappers
@pytest.mark.parametrize("model", list(CONTEXTS))
def test_longer_context_is_used(model):
    """가장 오래된 절반만 바꿔도 예측이 달라져야 한다. 같으면 모델이 앞쪽을 잘라 버린 것이다."""
    python = python_of(model)
    if python is None:
        pytest.skip(f".venv-{model} 환경이 없음")
    lengths = [str(v) for v in CONTEXTS[model]]
    done = subprocess.run(
        [str(python), str(ROOT / "tests" / "context_check.py"), model, *lengths],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=ROOT,
        timeout=1800,
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, f"{model} 실행 실패:\n{done.stderr[-2000:]}"
    result = json.loads(lines[-1][len("RESULT ") :])
    for length in lengths:
        assert result[length] > 1e-6, f"{model}: 입력 {length}의 앞쪽 절반을 쓰지 않음"


@pytest.mark.wrappers
@pytest.mark.parametrize("model", CONFIG.get("multivariate", {}).get("models", []))
def test_companion_variables_are_used(model):
    """동반 변수를 바꾸면 대상 변수의 예측이 달라져야 한다."""
    python = python_of(model)
    if python is None:
        pytest.skip(f".venv-{model} 환경이 없음")
    done = subprocess.run(
        [str(python), str(ROOT / "tests" / "multivariate_check.py"), model],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=ROOT,
        timeout=1800,
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, f"{model} 실행 실패:\n{done.stderr[-2000:]}"
    result = json.loads(lines[-1][len("RESULT ") :])
    assert result["shape"][1:] == [len(check.QUANTILES), 48], model
    assert result["finite"], model
    assert result["change_from_alone"] > 1e-6, model
    assert result["change_between_companions"] > 1e-6, model


def test_seasonal_naive_repeats_last_season():
    """기준 방법은 모델 없이 돌므로 기본 실행에 포함한다."""
    cases = check.make_cases()
    request = ForecastRequest(
        contexts=[cases["sine"][: check.CONTEXT]],
        horizon=check.HORIZON,
        freq="H",
        season=check.SEASON,
        quantiles=check.QUANTILES,
    )
    pred = build_forecaster("seasonal_naive").predict(request)
    median = int(np.argmin(np.abs(check.QUANTILES - 0.5)))
    assert pred.shape == (1, len(check.QUANTILES), check.HORIZON)
    # 주기가 24인 사인 곡선은 한 주기 전 값과 정확히 같다.
    assert np.allclose(pred[0, median], cases["sine"][check.CONTEXT :], atol=1e-9)
