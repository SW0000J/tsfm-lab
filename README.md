# tsfm-lab

Time-Series Foundation Model(TSFM, 시계열 파운데이션 모델)을 하나씩 읽고 돌려 보면서, 같은 조건에서 예측 성능을 비교하는 공부용 저장소입니다.

> **1단계 결과가 있습니다.** 클라우드 관측 데이터 7종에서 TSFM 7종과 베이스라인 5종을 CPU로 돌려 비교했습니다. 모델별 구조 해설은 각 모델 디렉토리의 README에, 모델 간 설계 차이는 [docs/model-comparison.md](docs/model-comparison.md)에 있습니다. 진행 상황은 [진행 순서](#진행-순서)에 표시합니다.

| 하려는 일 | 볼 곳 |
|---|---|
| 이 저장소가 무엇을 하는지 | [목표](#목표), [대상 모델](#대상-모델) |
| 모델 하나의 구조를 이해 | `src/tsfm_lab/models/<모델>/README.md` |
| 일곱 모델의 설계가 어디서 갈리는지 | [docs/model-comparison.md](docs/model-comparison.md) |
| 베이스라인의 동작과 설정 | [src/tsfm_lab/baselines/README.md](src/tsfm_lab/baselines/README.md) |
| 비교 결과 | [결과](#결과), [outputs/reports/results.md](outputs/reports/results.md) |
| 실험을 직접 돌리기 | [실행 방법](#실행-방법) |
| 비교 실험의 조건 | [평가 데이터](#평가-데이터), [평가 규약](#평가-규약) |
| 폴더가 어떻게 나뉘어 있는지 | [디렉토리](#디렉토리) |
| 모델을 새로 추가 | [모델 추가하기](#모델-추가하기), [docs/model-readme-template.md](docs/model-readme-template.md) |
| 커밋, 브랜치, PR 규칙 | [CONTRIBUTING.md](CONTRIBUTING.md) |

## 목표

1. **모델 이해**: 모델마다 논문을 읽고, 입력을 어떻게 바꾸고 어떤 구조로 무엇을 출력하는지를 그 모델의 README에 정리합니다.
2. **같은 조건의 비교**: 모든 모델과 베이스라인을 같은 데이터, 같은 예측 길이, 같은 지표로 평가합니다.
3. **재현**: 설정 파일과 명령만으로 결과 표를 다시 만들 수 있게 합니다.

이 저장소는 모델을 학습하지 않습니다. 공개된 사전학습 가중치를 내려받아 추가 학습 없이 예측하는 제로샷(zero-shot) 성능만 봅니다. 학습이 들어가는 곳은 베이스라인뿐이며, 통계 방법을 시계열마다 적합(fit)하는 정도입니다.

## 용어

| 용어 | 원어 | 뜻 |
|---|---|---|
| TSFM | Time-Series Foundation Model | 여러 분야의 시계열을 대량으로 사전학습해, 처음 보는 시계열도 추가 학습 없이 예측하는 모델 |
| 제로샷 | zero-shot | 평가 데이터로 학습하지 않고 사전학습 가중치 그대로 예측하는 것 |
| 가중치 공개 | open weights | 학습된 파라미터 파일을 내려받을 수 있는 것. 사용 조건은 모델마다 다름 |
| 입력 길이 | context length | 예측할 때 모델에 넣는 과거 값의 개수 |
| 예측 길이 | horizon | 한 번에 예측하는 미래 값의 개수 |
| 패치 | patch | 연속한 값 여러 개를 묶어 입력 단위 하나로 만든 것 |
| 분위수 예측 | quantile forecast | 값 하나가 아니라 10%, 50%, 90% 같은 분위수를 함께 내는 예측 |
| 베이스라인 | baseline | 새 모델이 넘어야 하는 비교 기준. 여기서는 단순하거나 오래된 통계 방법 |
| 롤링 윈도우 | rolling window | 예측 시작 시점을 옮겨 가며 같은 시계열을 여러 번 평가하는 방법 |
| MASE | Mean Absolute Scaled Error | 절대 오차를 Seasonal Naive의 오차로 나눈 값. 1보다 작으면 Seasonal Naive보다 정확 |
| CRPS | Continuous Ranked Probability Score | 예측 분포 전체가 실제 값과 얼마나 가까운지 재는 지표. 작을수록 좋음 |
| WQL | Weighted Quantile Loss | 분위수 예측의 오차를 실제 값의 크기로 나눈 지표. CRPS를 분위수 몇 개로 근사한 값 |

## 대상 모델

일곱 모델을 다룹니다. Toto는 1.0과 2.0을, Chronos는 Chronos-Bolt와 Chronos-3를 따로 넣었습니다. GPU 없이 CPU로 돌리므로 모델마다 작은 가중치를 골랐습니다. Chronos-Bolt, Moirai, Toto 2.0, Chronos-3는 다른 크기의 가중치도 따로 실행해 [크기별로 비교](#가중치-크기별-결과)했습니다. 모델 이름을 누르면 그 모델의 디렉토리(해설 README와 래퍼 코드)로 갑니다.

| 모델 | 기관 | 사용한 가중치 | 파라미터 수 | 출력 | 해설 | 코드 |
|---|---|---|---|---|---|---|
| [Chronos](src/tsfm_lab/models/chronos/) | Amazon | `amazon/chronos-bolt-small` | 약 4,770만 | 분위수 | [README](src/tsfm_lab/models/chronos/README.md) | [forecaster.py](src/tsfm_lab/models/chronos/forecaster.py) |
| [TimesFM](src/tsfm_lab/models/timesfm/) | Google | `google/timesfm-2.5-200m-pytorch` | 약 2억 3,100만 | 분위수 | [README](src/tsfm_lab/models/timesfm/README.md) | [forecaster.py](src/tsfm_lab/models/timesfm/forecaster.py) |
| [Moirai](src/tsfm_lab/models/moirai/) | Salesforce | `Salesforce/moirai-1.1-R-small` | 약 1,380만 | 표본 | [README](src/tsfm_lab/models/moirai/README.md) | [forecaster.py](src/tsfm_lab/models/moirai/forecaster.py) |
| [TTM](src/tsfm_lab/models/ttm/) | IBM | `ibm-granite/granite-timeseries-ttm-r2` | 약 81만 | 점 예측 | [README](src/tsfm_lab/models/ttm/README.md) | [forecaster.py](src/tsfm_lab/models/ttm/forecaster.py) |
| [Toto 1.0](src/tsfm_lab/models/toto/) | Datadog | `Datadog/Toto-Open-Base-1.0` | 약 1억 5,100만 | 표본 | [README](src/tsfm_lab/models/toto/README.md) | [forecaster.py](src/tsfm_lab/models/toto/forecaster.py) |
| [Toto 2.0](src/tsfm_lab/models/toto2/) | Datadog | `Datadog/Toto-2.0-22m` | 약 2,190만 | 분위수 | [README](src/tsfm_lab/models/toto2/README.md) | [forecaster.py](src/tsfm_lab/models/toto2/forecaster.py) |
| [Chronos-3](src/tsfm_lab/models/chronos3/) | Amazon | `amazon/chronos-3-small` | 약 1억 5,570만 | 분위수 | [README](src/tsfm_lab/models/chronos3/README.md) | [forecaster.py](src/tsfm_lab/models/chronos3/forecaster.py) |

아래는 설계 요약입니다. 자세한 구조는 모델별 README에, 일곱 모델을 나란히 놓은 비교는 [docs/model-comparison.md](docs/model-comparison.md)에 있습니다.

| 모델 | 설계 특징 | 논문 |
|---|---|---|
| [Chronos](src/tsfm_lab/models/chronos/) | 값을 크기 조정하고 구간으로 나눠 토큰으로 바꾼 뒤 언어 모델 구조(T5)로 다음 토큰을 예측. 사용한 Chronos-Bolt는 패치를 받아 분위수를 한 번에 내는 후속 구조 | [arXiv:2403.07815](https://arxiv.org/abs/2403.07815) |
| [TimesFM](src/tsfm_lab/models/timesfm/) | 패치를 입력으로 받는 디코더 전용(decoder-only) 트랜스포머 | [arXiv:2310.10688](https://arxiv.org/abs/2310.10688) |
| [Moirai](src/tsfm_lab/models/moirai/) | 가려 둔 미래 구간을 채우는 인코더. 변수 개수와 주기가 달라도 한 모델로 처리 | [arXiv:2402.02592](https://arxiv.org/abs/2402.02592) |
| [TTM](src/tsfm_lab/models/ttm/) | 트랜스포머가 아닌 MLP 기반의 소형 모델(Tiny Time Mixers) | [arXiv:2401.03955](https://arxiv.org/abs/2401.03955) |
| [Toto 1.0](src/tsfm_lab/models/toto/) | 관측 메트릭으로 사전학습한 디코더 전용 트랜스포머. 스튜던트 t 혼합 분포를 내고 변수 간 주의 층이 있음 | [arXiv:2505.14766](https://arxiv.org/abs/2505.14766) |
| [Toto 2.0](src/tsfm_lab/models/toto2/) | Toto 1.0의 후속. 분위수 9개를 직접 내고, 예측 구간을 가려진 패치로 붙여 한 번의 계산으로 모두 냄. 크기가 다른 가중치 다섯 개가 공개됨 | [arXiv:2605.20119](https://arxiv.org/abs/2605.20119) |
| [Chronos-3](src/tsfm_lab/models/chronos3/) | 패치를 받는 인코더 전용 트랜스포머. 모든 층에서 같은 그룹의 시계열과 공변량을 참조하고, 분위수 103개를 직접 냄. 크기가 다른 가중치 다섯 개가 공개됨 | 찾지 못함 (코드와 안내문 기준) |

Moirai의 가중치는 비상업 라이선스(CC-BY-NC-4.0)이고 나머지는 Apache-2.0입니다. TimeGPT처럼 가중치를 공개하지 않고 API로만 쓰는 모델은 다루지 않습니다. 이후 후보는 Chronos-2, TiRex, Sundial, Lag-Llama, MOMENT입니다.

### 베이스라인

다섯 방법의 동작과 설정은 [베이스라인 README](src/tsfm_lab/baselines/README.md)에, 구현은 [forecasters.py](src/tsfm_lab/baselines/forecasters.py)에 있습니다.

| 방법 | 하는 일 | 적합 필요 |
|---|---|---|
| Seasonal Naive | 한 주기 전의 값을 그대로 예측값으로 사용 | 없음 |
| Naive | 마지막 값을 그대로 예측값으로 사용 | 없음 |
| AutoETS | 수준, 추세, 계절 성분을 지수평활로 추정. 성분 조합을 자동 선택 | 구간마다 |
| AutoTheta | 계절 성분을 떼어 낸 뒤 Theta 방법으로 예측 | 구간마다 |
| AutoARIMA | 차분과 자기회귀, 이동평균 차수를 자동 선택 | 구간마다 |

Seasonal Naive는 모든 지표의 기준입니다. 다른 방법의 점수는 Seasonal Naive 대비 상대 점수로 바꿔 비교합니다.

통계 방법에는 제약이 두 가지 있습니다. AutoETS는 주기가 24를 넘으면 계절 성분을 다루지 못합니다. AutoARIMA는 주기가 긴 계절 모형을 CPU로 적합하면 구간 하나에 몇 분씩 걸려, 주기가 24를 넘으면 비계절로 적합합니다. 이 저장소의 데이터는 대부분 주기가 288(5분 간격의 하루) 이상이라 두 방법은 사실상 비계절 모형입니다.

## 평가 데이터

클라우드와 IT 운영에서 나온 관측 지표만 씁니다. 다변량 시계열은 변수마다 단변량 시계열로 나눕니다.

| 데이터셋 | 내용 | 간격 | 평가한 시계열 | 평가 구간 | 출처 |
|---|---|---|---|---|---|
| huawei_requests | Huawei Cloud 서버리스 함수 요청 수, 데이터센터 4곳 | 5분 | 50 | 500 | [sir-lab/time-series-fm-dataset](https://github.com/sir-lab/time-series-fm-dataset) |
| bitbrains_fast_storage | Bitbrains VM 자원 사용량 | 5분 | 100 (2,500 중 추출) | 1,000 | [GIFT-Eval](https://huggingface.co/datasets/Salesforce/GiftEval) |
| bitbrains_rnd | Bitbrains VM 자원 사용량 | 5분 | 100 (1,000 중 추출) | 1,000 | GIFT-Eval |
| bizitobs_l2c | BizITObs 업무 지표와 IT 지표 | 5분 | 7 | 70 | GIFT-Eval |
| bizitobs_service | BizITObs 서비스 관측 지표 | 10초 | 42 | 420 | GIFT-Eval |
| bizitobs_application | BizITObs 애플리케이션 관측 지표 | 10초 | 2 | 20 | GIFT-Eval |
| boomlet | Datadog 관측 지표 벤치마크 BOOM의 부분집합, 묶음 32개 | 10초~1시간 | 128 (묶음마다 변수 4개 추출) | 1,280 | [Datadog/BOOM](https://huggingface.co/datasets/Datadog/BOOM) |

합계는 시계열 429개, 평가 구간 4,290개입니다. 데이터는 `data/`에 내려받고 저장소에 올리지 않습니다.

Alibaba 2018, Google Borg 2011, Azure 2017 트레이스는 쓰지 않습니다. 사전학습 데이터 모음인 LOTSA와 GiftEvalPretrain에 들어 있어, 이 모음으로 학습한 모델에는 제로샷 평가가 되지 않습니다.

## 평가 규약

모든 모델과 베이스라인에 똑같이 적용합니다. 값은 [configs/experiment.yaml](configs/experiment.yaml)과 [configs/datasets.yaml](configs/datasets.yaml)에 적고, 코드에 직접 쓰지 않습니다.

| 항목 | 값 |
|---|---|
| 예측 길이 | 주기의 단위별 고정: 초 단위 60, 분·시간 단위 48 |
| 입력 길이 | TSFM은 512, 통계 베이스라인은 2,048 |
| 평가 구간 | 시계열 끝 10%에서 겹치지 않는 롤링 윈도우, 시계열마다 최대 10개 |
| 한 주기의 길이 | 초 단위는 1시간, 분·시간 단위는 하루. 5분 간격이면 288, 10초 간격이면 360 |
| 결측값 | 입력은 직전 값으로 채움. 정답의 결측 시점은 지표에서 제외 |
| 점 예측 지표 | MASE (중앙값 예측 기준). 분모는 예측 시작 전 전체 과거의 Seasonal Naive 오차 |
| 확률 예측 지표 | WQL (분위수 0.1~0.9, 9개) |
| 집계 | 과제별로 Seasonal Naive 대비 상대 점수를 구해, 데이터셋 안에서 기하평균하고 다시 데이터셋 사이에서 기하평균 |
| 함께 기록 | 추론 시간, 가중치 이름, 패키지 버전, 시드 |

과제는 점수를 따로 내는 단위입니다. 보통 데이터셋 하나가 과제 하나이고, huawei_requests는 데이터센터마다, boomlet은 묶음마다 과제를 나눕니다. 묶음마다 주기와 값의 크기가 달라 한데 섞으면 값이 큰 묶음이 WQL을 좌우하기 때문입니다.

알아 둘 조건이 네 가지 있습니다.

- **입력 길이 512의 한계**: 5분 간격에서 512개는 이틀이 안 됩니다. TSFM은 주 단위 반복을 볼 수 없습니다. 모든 모델이 받을 수 있는 길이로 맞춘 결과이며, 입력을 늘린 실험은 2단계에서 합니다.
- **통계 베이스라인의 입력 길이**: 계절 성분을 추정하려면 두 주기 이상이 필요해 TSFM보다 긴 2,048개를 줍니다. Seasonal Naive도 이 길이를 받습니다.
- **사전학습 데이터와의 중복**: 평가 데이터가 모델의 사전학습 데이터에 들어 있으면 제로샷 비교가 아닙니다. 모델 카드에 공개된 목록에서는 위 데이터셋을 찾지 못했지만, Chronos-Bolt와 TimesFM 2.5는 학습 데이터 전체 목록을 확인하지 못했습니다. **Chronos-3는 예외입니다.** 학습 데이터 목록에 Datadog BOOM이 올라 있어, BOOM의 부분집합인 `boomlet`에서 Chronos-3의 점수는 제로샷 점수가 아닙니다. 그래서 결과에 BOOMLET을 뺀 점수를 함께 적습니다.
- **표본 추출**: CPU로 돌리기 위해 Bitbrains와 BOOMLET에서 일부만 뽑았습니다. 시드를 고정해 모든 방법이 같은 시계열을 받습니다. 공개 순위표의 점수와는 표본과 예측 길이가 달라 직접 비교할 수 없습니다.

## 디렉토리

```text
tsfm-lab/
├─ README.md                  이 문서
├─ CONTRIBUTING.md            커밋, 브랜치, PR 규칙
├─ pyproject.toml             공통 의존성과 도구 설정
├─ configs/
│  ├─ experiment.yaml         평가 규약: 입력·예측 길이, 분위수, 실행할 방법
│  └─ datasets.yaml           평가 데이터셋과 표본 추출
├─ data/                      내려받은 데이터 (저장소에 올리지 않음)
├─ docs/
│  ├─ model-comparison.md        일곱 모델의 설계 차이 종합 정리
│  └─ model-readme-template.md   모델별 README의 공통 목차
├─ src/tsfm_lab/
│  ├─ common/                 데이터 읽기와 평가 구간, 지표, 공통 예측 인터페이스
│  ├─ models/
│  │  ├─ chronos/             모델마다 README.md, forecaster.py, requirements.txt
│  │  ├─ timesfm/
│  │  ├─ moirai/
│  │  ├─ ttm/
│  │  ├─ toto/
│  │  ├─ toto2/
│  │  └─ chronos3/
│  ├─ baselines/              Seasonal Naive, Naive, AutoETS, AutoTheta, AutoARIMA
│  └─ experiments/            데이터 받기, 예측 실행, 평가
├─ tests/                     지표 시험
└─ outputs/
   ├─ predictions/            방법×데이터셋 예측값 (저장소에 올리지 않음)
   ├─ metrics/                과제별, 데이터셋별, 전체 지표
   ├─ figures/                예측 그림, 비교 그림
   └─ reports/                비교 결과 표
```

구조를 이렇게 나눈 이유는 세 가지입니다.

- **모델마다 디렉토리 하나**: 해설(README), 코드(래퍼), 전용 의존성을 한곳에 둡니다. 모델 하나를 공부할 때 그 디렉토리만 보면 됩니다.
- **모델 전용 환경 분리**: TSFM 패키지는 서로 요구하는 버전이 달라 한 환경에 함께 설치되지 않습니다. 실제로 Moirai는 numpy 1.26과 PyTorch 2.4를, 나머지는 numpy 2와 더 새로운 PyTorch를 요구합니다. 공통 의존성만 `pyproject.toml`에 두고, 모델마다 `.venv-<모델>` 환경을 따로 만듭니다.
- **예측과 평가 분리**: 예측 실행은 모델별 환경에서 돌려 예측값을 파일로 저장하고, 평가는 저장된 파일만 읽습니다. 환경이 달라도 같은 코드로 채점하고, 지표를 바꿀 때 추론을 다시 하지 않습니다.

### 올리지 않는 것

데이터셋, 모델 가중치, 예측값은 저장소에 올리지 않습니다. 두 단계로 막습니다.

- `.gitignore`가 `data/`, `outputs/predictions/`, 가중치와 데이터 파일 확장자(`.safetensors`, `.pt`, `.arrow`, `.parquet`, `.zip` 등)를 제외합니다.
- pre-commit의 `no-data-or-weights` 검사가 같은 경로와 확장자를 커밋할 때 거부합니다. `git add -f`로 넣어도 막습니다.

가중치는 Hugging Face 캐시에 내려받으며, 캐시는 저장소 밖(사용자 홈)에 있습니다.

### 공통 예측 인터페이스

모든 모델과 베이스라인은 같은 형태를 따릅니다.

- 입력: 시계열 묶음의 과거 값(입력 길이만큼), 예측 길이, 주기, 한 주기의 길이, 분위수
- 출력: `[시계열, 분위수, 예측 길이]` 모양의 분위수 예측. 점 예측만 내는 모델은 모든 분위수 자리에 같은 값을 넣고, 확률 예측 지표에서 뺍니다.

정의는 [src/tsfm_lab/common/interface.py](src/tsfm_lab/common/interface.py)에 있습니다.

## 실행 방법

Python 3.12와 [uv](https://docs.astral.sh/uv/)가 필요합니다. 아래는 Windows 기준이며, Linux와 macOS에서는 `.venv-<모델>/Scripts/python.exe`를 `.venv-<모델>/bin/python`으로 바꿉니다.

```shell
# 1. 공통 환경과 커밋 검사
uv sync
uv run pre-commit install

# 2. 데이터 받기 (약 650MB, data/ 아래)
uv run python -m tsfm_lab.experiments.download_data

# 3. 베이스라인 예측 (공통 환경)
uv run python -m tsfm_lab.experiments.run_forecast --model seasonal_naive

# 4. 모델 예측 (모델 전용 환경, chronos 자리에 timesfm, moirai, ttm, toto, toto2, chronos3)
uv venv --python 3.12 .venv-chronos
uv pip install --python .venv-chronos/Scripts/python.exe -e . -r src/tsfm_lab/models/chronos/requirements.txt
.venv-chronos/Scripts/python.exe -m tsfm_lab.experiments.run_forecast --model chronos

# 5. 평가와 결과 표
uv run python -m tsfm_lab.experiments.evaluate

# 6. 결과 그림 (5번이 만든 지표 파일만 읽음)
uv run python -m tsfm_lab.experiments.plot_results
# 예측 예시 그림 (3, 4번이 만든 예측값이 필요)
uv run python -m tsfm_lab.experiments.plot
# 방법 × 데이터셋마다 실제 값과 예측값을 그린 그림 (예측값이 필요)
uv run python -m tsfm_lab.experiments.plot_forecasts

# 7. 가중치 크기별 비교 (크기 이름은 configs/experiment.yaml의 size_variants)
.venv-chronos/Scripts/python.exe -m tsfm_lab.experiments.run_forecast --model chronos-base
.venv-chronos/Scripts/python.exe -m tsfm_lab.experiments.describe_weights chronos-base
.venv-moirai/Scripts/python.exe -m tsfm_lab.experiments.run_forecast --model moirai --seed 1
uv run python -m tsfm_lab.experiments.evaluate_sizes
uv run python -m tsfm_lab.experiments.plot_sizes

# 8. 입력 길이별 비교 (방법과 길이는 configs/experiment.yaml의 context_variants)
.venv-timesfm/Scripts/python.exe -m tsfm_lab.experiments.run_forecast --model timesfm --context 1024
uv run python -m tsfm_lab.experiments.run_forecast --model auto_theta --context 512
uv run python -m tsfm_lab.experiments.evaluate_contexts
uv run python -m tsfm_lab.experiments.plot_contexts

# 9. 다변량 입력 비교 (모델과 변수의 최대 개수는 configs/experiment.yaml의 multivariate)
.venv-moirai/Scripts/python.exe -m tsfm_lab.experiments.run_forecast --model moirai --multivariate
.venv-moirai/Scripts/python.exe -m tsfm_lab.experiments.run_forecast --model moirai --shuffle-covariates
.venv-moirai/Scripts/python.exe -m tsfm_lab.experiments.run_forecast --model moirai --permute-covariates
.venv-toto/Scripts/python.exe -m tsfm_lab.experiments.run_forecast --model toto --multivariate --max-memory 0.8
.venv-toto2/Scripts/python.exe -m tsfm_lab.experiments.run_forecast --model toto2 --multivariate --max-memory 0.8
.venv-chronos3/Scripts/python.exe -m tsfm_lab.experiments.run_forecast --model chronos3 --multivariate --max-memory 0.8
uv run python -m tsfm_lab.experiments.evaluate_multivariate
uv run python -m tsfm_lab.experiments.plot_multivariate
```

- 3번은 `naive`, `auto_ets`, `auto_theta`, `auto_arima`에도 반복합니다. AutoTheta와 AutoARIMA는 CPU에서 각각 한 시간 이상 걸립니다.
- `--limit 8`을 붙이면 데이터셋마다 구간 8개만 돌려 설치와 래퍼를 빠르게 확인합니다. 이때는 예측값을 저장하지 않습니다.
- 5번은 일곱 데이터셋의 예측값이 모두 있는 방법만 평가하고, 없는 방법은 표 아래에 적습니다.
- 7번의 `describe_weights`는 가중치를 불러와 파라미터 수와 리비전을 `outputs/metrics/weights/`에 적습니다. `--seed`는 표본을 뽑는 모델(Moirai)의 시드를 바꿔 `outputs/predictions/moirai@seed1/`에 따로 저장하며, `evaluate_sizes`가 시드에 따른 점수의 흔들림을 재는 데 씁니다. Toto 2.0의 크기는 `toto2-4m`, `toto2-313m`, `toto2-1b`처럼 이름 뒤에 붙이고, 크기를 적지 않은 `toto2`는 22M입니다. Chronos-3는 `chronos3-tiny`, `chronos3-mini`, `chronos3-base`, `chronos3-large`이고, 크기를 적지 않은 `chronos3`는 small입니다.
- 8번의 `--context`는 모델에 넣는 과거 값의 개수만 바꿔 `outputs/predictions/timesfm@ctx1024/`에 따로 저장합니다. 평가 구간과 MASE의 분모는 바뀌지 않습니다. `evaluate_contexts`는 짝 비교를 여러 번 해서 약 15분 걸립니다.
- 9번의 `--multivariate`는 대상 변수와 같은 묶음의 다른 변수를 함께 넣어 `outputs/predictions/moirai@mv/`에 저장합니다. 대조용 옵션은 두 가지입니다. `--shuffle-covariates`는 다른 묶음의 변수를 넣어 `moirai@mvshuffle/`에, `--permute-covariates`는 같은 묶음의 변수를 시간 순서만 뒤섞어 넣어 `moirai@mvpermute/`에 저장합니다. `--max-variates 8`을 주면 설정 대신 그 개수를 쓰고 `moirai@mv8/`처럼 이름에 개수를 붙입니다. Toto 1.0, Toto 2.0, Chronos-3도 같은 세 가지를 실행합니다. Toto 1.0은 `--seed 1` 실행도 필요하고, Toto 2.0과 Chronos-3는 표본을 뽑지 않아 시드 실행이 없습니다.
- `--max-memory 0.8`은 그 실행이 쓸 수 있는 메모리를 전체의 80%로 제한합니다. 넘겨서 할당하려 하면 오류로 끝납니다. Toto 1.0에 여러 변수를 넣으면 메모리를 많이 써서 넣은 옵션이고, 모든 실행에 쓸 수 있습니다.

## 진행 순서

| 순서 | 할 일 | 상태 |
|---|---|---|
| 1 | 디렉토리 구조, 개발 규칙, 문서 틀 | 완료 |
| 2 | 평가 규약 확정: 데이터셋, 입력·예측 길이, 지표 | 완료 (1단계) |
| 3 | 공통 인터페이스, 데이터 분할, 지표 구현 | 완료 |
| 4 | 베이스라인 구현과 기준 점수 | 완료 |
| 5 | 모델별 래퍼 구현 | 완료 |
| 6 | 전체 비교 실험과 결과 표 | 완료 (1단계, CPU) |
| 7 | 모델별 README의 구조 해설 | 완료 (설치된 코드 기준) |
| 8 | 2단계: 전체 데이터, 추가 모델 | 예정 |
| 9 | 모델 간 설계 차이 정리 | 완료 ([docs/model-comparison.md](docs/model-comparison.md)) |
| 10 | 가중치 크기별 비교 | 완료 (Chronos-Bolt 네 크기, Moirai 1.1-R 세 크기, Toto 2.0 네 크기, Chronos-3 다섯 크기) |
| 11 | 입력 길이별 비교 | 완료 (TSFM 일곱 개와 AutoTheta, 512 ~ 4,096개) |
| 12 | 다변량 입력 비교 | 완료 (Moirai 1.1-R, Toto 1.0, Toto 2.0, Chronos-3, 변수 최대 4개) |

## 결과

1단계(CPU, 일곱 데이터셋, 평가 구간 4,290개) 결과입니다. 값은 Seasonal Naive 대비 상대 점수의 데이터셋 간 기하평균이고, 1보다 작으면 Seasonal Naive보다 정확합니다.

| 방법 | 종류 | 상대 MASE (점 예측) | 상대 WQL (확률 예측) |
|---|---|---:|---:|
| [Seasonal Naive](src/tsfm_lab/baselines/) | 베이스라인 | 1.000 | 1.000 |
| [Naive](src/tsfm_lab/baselines/) | 베이스라인 | 0.962 | 0.783 |
| [AutoETS](src/tsfm_lab/baselines/) | 베이스라인 | 1.047 | 발산 |
| [AutoTheta](src/tsfm_lab/baselines/) | 베이스라인 | 0.633 | 0.501 |
| [AutoARIMA](src/tsfm_lab/baselines/) | 베이스라인 | 0.925 | 0.665 |
| [Chronos-Bolt (small)](src/tsfm_lab/models/chronos/) | TSFM | 0.709 | 0.485 |
| [TimesFM 2.5 (200M)](src/tsfm_lab/models/timesfm/) | TSFM | 0.676 | 0.420 |
| [Moirai 1.1-R (small)](src/tsfm_lab/models/moirai/) | TSFM | 0.860 | 0.578 |
| [TTM r2](src/tsfm_lab/models/ttm/) | TSFM | 0.909 | 없음 (점 예측만 냄) |
| [Toto 1.0 (151M)](src/tsfm_lab/models/toto/) | TSFM | 0.639 | 0.420 |
| [Toto 2.0 (22M)](src/tsfm_lab/models/toto2/) | TSFM | 0.637 | 0.406 |
| [Chronos-3 (small)](src/tsfm_lab/models/chronos3/) | TSFM | 0.599 | 0.376 |

읽을 때 알아 둘 점입니다.

- 점 예측(MASE)과 확률 예측(WQL) 모두 Chronos-3(0.599, 0.376)가 가장 낮습니다. 점 예측은 AutoTheta(0.633), Toto 2.0(0.637), Toto 1.0(0.639)이 그다음이고, 확률 예측은 Toto 2.0(0.406)이 그다음이며 Toto 1.0과 TimesFM 2.5가 0.420으로 같습니다(소수 넷째 자리에서 갈립니다). 모델 사이의 짝 비교는 하지 않아 이 차이의 범위는 알 수 없습니다.
- **Chronos-3의 점수는 조건을 함께 읽어야 합니다.** 학습 데이터 목록에 BOOM이 있어 `boomlet` 점수는 제로샷이 아닙니다(BOOMLET을 뺀 점수는 0.616, 0.369). AutoTheta보다 점 예측이 낮은 첫 TSFM이지만 AutoTheta는 과거 값 2,048개를 받습니다. 기본 설정이 입력 1,024개 이하에서 각 시점을 4번 반복해 넣고, 부호를 뒤집어 한 번 더 예측해 평균합니다. 래퍼는 한 배치의 시계열이 서로 참조하는 설정(`cross_learning`)만 껐습니다. 같은 시계열의 평가 구간이 한 배치에 들어가 뒤쪽 구간의 입력이 앞쪽 구간의 정답을 담기 때문입니다. 논문은 찾지 못해 구조는 코드에서 읽었습니다.
- AutoTheta가 Toto 계열과 TimesFM 2.5보다 낮은 것은 `bizitobs_service`(0.580)와 `bizitobs_application`(0.419) 두 데이터셋에서 나옵니다. `huawei_requests`, Bitbrains 두 데이터셋, `boomlet`에서는 TimesFM 2.5가 AutoTheta보다 낮고, `bizitobs_l2c`에서는 차이가 0.02 이내입니다.
- **이 표는 입력 길이가 서로 다른 결과입니다.** 통계 베이스라인에는 과거 값 2,048개를, TSFM에는 512개를 넣었습니다. AutoTheta에 512개만 넣으면 상대 MASE가 0.935로 올라 TSFM 일곱 개 모두보다 높아집니다. 길이를 맞춘 결과는 아래 "입력 길이별 결과"에 있습니다.
- AutoETS의 WQL은 Bitbrains 두 데이터셋에서 분위수 예측값이 실제 값의 범위를 크게 벗어나 `발산`으로 적었습니다. 점 예측(MASE)은 정상 범위입니다.
- `bizitobs_l2c`는 모든 방법이 0.2 안팎입니다. 이 데이터셋에서 Seasonal Naive의 오차가 커서 생긴 값이며, 방법 간 차이는 작습니다.
- 평가 대상은 표본입니다(Bitbrains는 데이터셋마다 시계열 100개, BOOMLET은 항목마다 변수 4개). 공개 순위표의 값과 직접 비교할 수 없습니다.
- 예측 시간은 모델마다 크게 다릅니다. 평가 구간 4,290개를 CPU에서 Toto 2.0(22M)은 11.2초(구간당 2.6밀리초), Toto 1.0은 2,691초(구간당 627밀리초)에 예측했습니다. Toto 1.0은 표본 100개를 뽑고, Toto 2.0은 분위수를 직접 냅니다. Chronos-3(small)는 513.7초(구간당 120밀리초)입니다. 방법별 시간은 [결과 보고서](outputs/reports/results.md)에 있습니다.
- 모델 크기가 서로 다릅니다(81만 ~ 2억 3,100만 파라미터). Toto 2.0(2,190만)은 Toto 1.0(1억 5,100만)의 약 7분의 1입니다. 같은 크기끼리의 비교가 아닙니다. 크기를 바꿔 본 결과는 아래 "가중치 크기별 결과"에 있습니다.
- Toto 1.0과 Toto 2.0은 Datadog의 관측 메트릭으로 사전학습했고, BOOMLET도 Datadog의 관측 메트릭입니다. Toto 1.0의 논문은 두 데이터가 서로 다른 환경에서 나와 겹치지 않는다고 적지만, 종류가 같은 데이터입니다. Toto 2.0은 기술 보고서와 가중치 안내문에 BOOM을 학습에서 뺐는지가 적혀 있지 않습니다. Chronos-3는 학습 데이터 목록에 BOOM 자체가 올라 있습니다. BOOMLET을 뺀 여섯 데이터셋의 상대 MASE는 Chronos-3 0.616, Toto 1.0 0.657, Toto 2.0 0.658, TimesFM 2.5 0.693, Chronos-Bolt 0.727이고, 상대 WQL은 Chronos-3 0.369, Toto 2.0 0.401, TimesFM 2.5 0.410, Toto 1.0 0.415입니다. 방법별 값은 [결과 보고서](outputs/reports/results.md)의 마지막 표에 있습니다.

### 전체 점수

![방법별 상대 MASE와 상대 WQL 막대 그림](outputs/figures/overall_scores.png)

### 데이터셋별 점수

칸의 색은 1(Seasonal Naive와 같음)을 회색으로 두고, 더 정확하면 파랑, 덜 정확하면 빨강입니다. 색의 범위는 0.5에서 2까지이고, 범위 밖의 값은 끝 색으로 칠합니다.

![방법과 데이터셋별 상대 점수 표 그림](outputs/figures/dataset_scores.png)

### 가중치 크기별 결과

Chronos-Bolt, Moirai 1.1-R, Toto 2.0, Chronos-3는 크기가 다른 가중치가 공개돼 있어, 평가 규약을 그대로 두고 가중치만 바꿔 실행했습니다. 위의 결과 표에는 넣지 않았습니다. 평가 결과를 보고 크기를 골라 표에 올리면 평가 데이터에 맞춰 설정을 고르는 것이 되기 때문입니다.

| 계열 | 크기 | 파라미터 수 | 상대 MASE | 상대 WQL | 구간당 예측 시간 (CPU) |
|---|---|---:|---:|---:|---:|
| [Chronos-Bolt](src/tsfm_lab/models/chronos/) | tiny | 865만 | 0.708 | 0.476 | 0.8밀리초 |
| | mini | 2,124만 | 0.720 | 0.490 | 1.7밀리초 |
| | small (결과 표의 크기) | 4,772만 | 0.709 | 0.485 | 3.8밀리초 |
| | base | 2억 529만 | 0.745 | 0.482 | 13.3밀리초 |
| [Moirai 1.1-R](src/tsfm_lab/models/moirai/) | small (결과 표의 크기) | 1,383만 | 0.860 | 0.578 | 33밀리초 |
| | base | 9,136만 | 0.840 | 0.547 | 47밀리초 |
| | large | 3억 1,097만 | 0.793 | 0.517 | 147밀리초 |
| [Toto 2.0](src/tsfm_lab/models/toto2/) | 4m | 414만 | 0.625 | 0.416 | 1.0밀리초 |
| | 22m (결과 표의 크기) | 2,192만 | 0.637 | 0.406 | 2.6밀리초 |
| | 313m | 3억 1,268만 | 0.594 | 0.360 | 29밀리초 |
| | 1b | 10억 4,103만 | 0.590 | 0.371 | 97밀리초 |
| [Chronos-3](src/tsfm_lab/models/chronos3/) | tiny | 2,474만 | 0.626 | 0.399 | 14밀리초 |
| | mini | 4,643만 | 0.625 | 0.403 | 29밀리초 |
| | small (결과 표의 크기) | 1억 5,565만 | 0.599 | 0.376 | 120밀리초 |
| | base | 4억 7,336만 | 0.598 | 0.367 | 381밀리초 |
| | large | 15억 748만 | 0.593 | 0.381 | 1,401밀리초 |

![가중치의 크기와 상대 점수의 관계](outputs/figures/size_scores.png)

- **Chronos-Bolt는 크기를 키워도 점수가 낮아지지 않았습니다.** 가장 큰 base와 가장 작은 tiny를 같은 평가 구간끼리 비교하면, 점수의 비가 MASE 1.052(95% 범위 0.979 ~ 1.128), WQL 1.012(0.970 ~ 1.054)로 범위가 1을 포함합니다.
- **Moirai 1.1-R은 large가 small보다 정확합니다.** 비가 MASE 0.923(0.889 ~ 0.952), WQL 0.894(0.854 ~ 0.937)입니다. 시드만 바꿨을 때의 흔들림(0.4% 이내)보다 큽니다. base와 small의 차이는 범위가 1을 포함합니다.
- **크기를 키운 Moirai large도 Chronos-Bolt tiny보다 점수가 높습니다.** 크기만으로 두 계열의 차이가 메워지지 않았습니다.
- **Toto 2.0은 22M에서 313M으로 갈 때 나아지고, 그 위에서는 나아지지 않았습니다.** 313M과 22M의 비가 MASE 0.932(0.908 ~ 0.952), WQL 0.886(0.855 ~ 0.920)입니다. 1B와 313M은 MASE의 차이가 없고(0.994, 0.979 ~ 1.012) WQL은 1B가 3.1% 높습니다(1.031, 1.011 ~ 1.052). 4M과 22M은 MASE의 차이를 말할 수 없습니다(22M / 4M 1.019, 0.977 ~ 1.063).
- **Toto 2.0의 가장 작은 4M(0.625)도 Chronos-Bolt와 Moirai 1.1-R의 모든 크기보다 상대 MASE가 낮습니다.** BOOMLET을 빼도 같습니다(0.640).
- **Chronos-3는 mini에서 small로 갈 때 나아지고, 그 위에서는 점 예측이 나아지지 않았습니다.** small과 mini의 비가 MASE 0.958(0.934 ~ 0.979), WQL 0.934(0.905 ~ 0.965)입니다. tiny와 mini는 차이를 말할 수 없고(0.999, 0.978 ~ 1.017), base는 small과 MASE의 차이가 없으며(0.998, 0.977 ~ 1.021) WQL만 2.5% 낮습니다(0.975, 0.956 ~ 0.997). large는 base와 MASE의 차이가 없고(0.992, 0.976 ~ 1.006) WQL은 3.8% 높습니다(1.038, 1.003 ~ 1.059). Toto 2.0의 1B와 313M에서 본 것과 같은 모양입니다.
- **Chronos-3의 예측 시간은 크기에 따라 가파르게 늡니다.** large는 평가 구간 전체에 6,012초가 걸려 이 저장소에서 실행한 방법 가운데 가장 깁니다. 다섯 크기 모두 `boomlet`이 학습 데이터에 들어 있었다는 조건은 같습니다.
- **Toto 2.0의 2.5B는 실행하지 못했습니다.** 가중치를 불러오는 중에 메모리 상한 80%(25.4GB)에 걸려 프로세스가 끝났습니다.
- 일곱 개의 클라우드 메트릭 데이터셋에서 나온 결과이고, 크기별 가중치의 학습 조건이 같은지는 안내문으로 확인하지 못했습니다.

짝 비교와 데이터셋별 값은 [크기별 보고서](outputs/reports/sizes.md)에, 크기를 비슷하게 맞춘 모델 간 비교는 [docs/model-comparison.md](docs/model-comparison.md)에 있습니다.

### 입력 길이별 결과

평가 규약은 TSFM에 과거 값 512개, 통계 베이스라인에 2,048개를 넣습니다. 다른 조건은 그대로 두고 넣는 과거 값의 개수만 바꿔 실행했습니다. 평가 구간, 기준 방법, MASE의 분모는 위의 결과 표와 같습니다. 칸의 값은 상대 MASE / 상대 WQL이고, **굵은 글씨**가 위 결과 표에 쓴 길이입니다.

| 방법 | 512개 | 1,024개 | 2,048개 | 4,096개 |
|---|---:|---:|---:|---:|
| [TimesFM 2.5 (200M)](src/tsfm_lab/models/timesfm/) | **0.676 / 0.420** | 0.554 / 0.339 | 0.537 / 0.335 | 0.520 / 0.328 |
| [Toto 1.0 (151M)](src/tsfm_lab/models/toto/) | **0.639 / 0.420** | 0.573 / 0.368 | 실행하지 않음 | 실행하지 않음 |
| [Toto 2.0 (22M)](src/tsfm_lab/models/toto2/) | **0.637 / 0.406** | 0.532 / 0.340 | 0.529 / 0.339 | 0.509 / 0.337 |
| [Chronos-3 (small)](src/tsfm_lab/models/chronos3/) | **0.599 / 0.376** | 0.500 / 0.327 | 0.493 / 0.325 | 0.474 / 0.306 |
| [Chronos-Bolt (small)](src/tsfm_lab/models/chronos/) | **0.709 / 0.485** | 0.726 / 0.461 | 0.795 / 0.486 | 받지 못함 |
| [Moirai 1.1-R (small)](src/tsfm_lab/models/moirai/) | **0.860 / 0.578** | 0.820 / 0.559 | 0.827 / 0.581 | 0.826 / 0.594 |
| [TTM r2](src/tsfm_lab/models/ttm/) | **0.909 / 없음** | 0.936 / 없음 | 0.860 / 없음 (1,536개) | 가중치 없음 |
| [AutoTheta](src/tsfm_lab/baselines/) | 0.935 / 0.658 | 0.639 / 0.488 | **0.633 / 0.501** | 실행하지 않음 |

![입력 길이와 상대 점수의 관계](outputs/figures/context_scores.png)

- **TimesFM 2.5, Toto 1.0, Toto 2.0은 과거를 더 넣으면 정확해집니다.** 512개와 같은 평가 구간끼리 비교한 MASE의 비가 TimesFM 2.5는 1,024개에서 0.819(95% 범위 0.781 ~ 0.863), 4,096개에서 0.769(0.731 ~ 0.831)이고, Toto 1.0은 1,024개에서 0.896(0.854 ~ 0.931)입니다. Toto 2.0은 1,024개에서 0.836(0.786 ~ 0.885), 2,048개에서 0.830(0.777 ~ 0.884), 4,096개에서 0.799(0.746 ~ 0.856)입니다. 차이의 대부분은 512개에서 1,024개로 갈 때 나옵니다.
- **Chronos-3도 과거를 더 넣으면 정확해지고, 네 길이 모두에서 두 지표가 가장 낮습니다.** 512개와 비교한 MASE의 비가 1,024개에서 0.834(0.781 ~ 0.891), 2,048개에서 0.823(0.772 ~ 0.883), 4,096개에서 0.790(0.723 ~ 0.860)입니다. 다만 이 모델은 이력이 1,024개 이하일 때만 각 시점을 4번 반복해 넣으므로, 1,024개와 2,048개 사이에서는 길이와 이 설정이 함께 바뀝니다. 다른 모델과 같은 평가 구간끼리 직접 비교한 범위는 구하지 않았고, `boomlet`은 이 모델의 학습 데이터에 들어 있었습니다(BOOMLET을 뺀 4,096개 점수는 0.471 / 0.292).
- **같은 길이에서 Toto 2.0과 TimesFM 2.5의 점수는 가깝습니다.** 상대 MASE는 네 길이 모두 Toto 2.0이 낮습니다(1,024개 0.532 대 0.554, 4,096개 0.509 대 0.520). 상대 WQL은 1,024개에서 0.340 대 0.339로 같은 수준이고, 4,096개에서는 TimesFM 2.5(0.328)가 Toto 2.0(0.337)보다 낮습니다. 두 모델을 같은 평가 구간끼리 직접 비교한 범위는 구하지 않았습니다.
- **Moirai 1.1-R은 점 예측만 약 4% 나아지고, Chronos-Bolt는 나아지지 않습니다.** Chronos-Bolt는 2,048개에서 MASE의 비가 1.121(1.041 ~ 1.170)로 오히려 올랐는데, 10초 단위 데이터 두 개에서 오른 결과입니다. 원인은 확인하지 않았습니다.
- **TTM r2는 입력 길이마다 가중치가 달라, 길이의 효과와 가중치의 차이를 가를 수 없습니다.** 1,536개 가중치가 512개 가중치보다 5.5% 정확하고(0.945, 0.920 ~ 0.975), 1,024개 가중치는 차이가 없습니다.
- **AutoTheta의 점 예측 1위는 입력 길이가 달라서 나온 결과입니다.** 512개로 맞추면 AutoTheta(0.935)가 여덟 방법 가운데 가장 높고, 1,024개로 맞추면 Chronos-3(0.500), Toto 2.0(0.532), TimesFM 2.5(0.554), Toto 1.0(0.573)이 AutoTheta(0.639)보다 낮습니다. 2,048개에서도 Chronos-3(0.493), Toto 2.0(0.529), TimesFM 2.5(0.537)가 AutoTheta(0.633)보다 낮습니다.
- **변화가 큰 곳은 10초 단위 데이터(`bizitobs_service`, `bizitobs_application`)입니다.** 한 주기가 360개여서 512개에는 주기가 두 번 들어가지 않습니다. TimesFM 2.5, Toto 1.0, Toto 2.0, Chronos-3, AutoTheta가 모두 이 두 데이터셋에서 크게 달라졌습니다.
- 위의 결과 표는 바꾸지 않았습니다. Chronos-Bolt의 4,096개는 모델이 2,048개까지만 읽어서, Toto 1.0의 2,048개 이상은 CPU에서 조합당 3시간을 넘겨서 뺐습니다. Toto 2.0은 4,096개도 71.8초에 끝났습니다. Chronos-3(small)는 4,096개에 870.1초가 걸렸습니다.

주기 단위별 짝 비교와 예측 시간은 [입력 길이별 보고서](outputs/reports/contexts.md)에, 모델별 해석은 각 모델 문서의 "입력 길이별 결과"에 있습니다.

### 다변량 입력 결과

평가 규약은 변수를 하나씩 따로 넣습니다. Moirai 1.1-R, Toto 1.0, Toto 2.0, Chronos-3는 여러 변수를 한 번에 받을 수 있어, 대상 변수와 같은 묶음(같은 가상 머신, 같은 서비스, 같은 데이터센터)의 다른 변수를 함께 넣어 실행했습니다. Chronos-3에는 과거 값만 아는 공변량으로 넣었습니다. 평가 구간, 지표, 입력 길이 512는 위의 결과 표와 같고, 점수는 대상 변수의 예측에만 매깁니다. 한 번에 넣는 변수는 대상 변수를 포함해 최대 4개입니다.

함께 넣은 변수의 정보가 쓰였는지 가리려고 대조 실행을 세 가지 했습니다.

- **다른 묶음의 변수**: 같은 개수의 변수를 주기가 같은 다른 묶음에서 가져와 같은 시각의 값으로 넣습니다.
- **순서를 섞은 변수**: 같은 묶음의 변수를 그대로 쓰되 과거 값의 시간 순서만 뒤섞어 넣습니다. 값의 크기와 분포는 그대로이고 대상 변수와의 시간 관계만 없어집니다.
- **시드 변경**: 대상 변수만 넣고 시드만 바꿉니다. 표본에 따른 흔들림의 크기를 보여 줍니다. 표본을 뽑지 않는 Toto 2.0과 Chronos-3에는 해당하지 않습니다.

칸의 값은 상대 MASE / 상대 WQL입니다.

| 방법 | 대상 변수만 | 같은 묶음의 변수 | 다른 묶음의 변수 | 순서를 섞은 변수 | 대상 변수만 (시드 변경) |
|---|---:|---:|---:|---:|---:|
| [Moirai 1.1-R (small)](src/tsfm_lab/models/moirai/) | **0.860 / 0.578** | 0.870 / 0.578 | 0.844 / 0.583 | 0.847 / 0.595 | 0.859 / 0.579 |
| [Toto 1.0 (151M)](src/tsfm_lab/models/toto/) | **0.639 / 0.420** | 0.634 / 0.416 | 0.643 / 0.421 | 0.640 / 0.424 | 0.639 / 0.421 |
| [Toto 2.0 (22M)](src/tsfm_lab/models/toto2/) | **0.637 / 0.406** | 0.608 / 0.390 | 0.618 / 0.397 | 0.617 / 0.398 | 해당 없음 |
| [Chronos-3 (small)](src/tsfm_lab/models/chronos3/) | **0.599 / 0.376** | 0.598 / 0.369 | 0.620 / 0.387 | 0.603 / 0.377 | 해당 없음 |

![다변량 입력의 짝 비교](outputs/figures/multivariate_ratios.png)

대조가 대조 구실을 하는지 보려고, 모델에 넣은 과거 구간에서 대상 변수와 함께 넣은 변수의 상관계수를 구했습니다. 값은 그 절댓값의 중앙값입니다.

| 데이터셋 | 같은 묶음의 변수 | 다른 묶음의 변수 | 순서를 섞은 변수 |
|---|---:|---:|---:|
| huawei_requests | 0.38 | 0.26 | 0.03 |
| bitbrains_fast_storage | 1.00 | 0.03 | 0.02 |
| bitbrains_rnd | 1.00 | 0.03 | 0.02 |
| bizitobs_l2c | 0.75 | 0.16 | 0.03 |
| bizitobs_service | 0.46 | 0.75 | 0.03 |
| bizitobs_application | 0.97 | 0.61 | 0.03 |
| boomlet | 0.09 | 0.04 | 0.03 |

- 순서를 섞은 변수는 모든 데이터셋에서 대상 변수와 상관이 없습니다(0.02 ~ 0.03).
- 다른 묶음의 변수는 같은 시각의 값이어서 상관이 남는 곳이 있습니다. `huawei_requests`는 0.26이고, `bizitobs_service`는 0.75로 같은 묶음(0.46)보다 높습니다. 이 두 데이터셋에서는 다른 묶음의 변수를 "무관한 변수"로 읽을 수 없습니다.
- `bitbrains` 두 데이터셋은 묶음의 두 변수가 같이 움직여(1.00) 함께 넣어도 새 정보가 없습니다. 값을 확인해 보니 한 변수가 다른 변수의 상수배입니다(같은 사용량을 단위만 다르게 적은 값). 변수마다 따로 정규화하면 같은 입력이 됩니다. `bitbrains_fast_storage`의 처음 100개 시계열 가운데 14개는 두 변수의 값 자체가 같았습니다. `boomlet`은 난수로 고른 변수가 대상 변수와 거의 무관합니다(0.09).

결과는 다음과 같습니다. 비는 같은 평가 구간끼리 비교한 값이고, 괄호 안은 95% 범위입니다.

- **전체로 보면 Moirai 1.1-R과 Toto 1.0은 차이가 있다고 말할 수 없습니다.** 대상 변수만 넣은 결과와 비교한 MASE의 비가 Moirai 1.1-R은 1.011(0.951 ~ 1.061), Toto 1.0은 0.992(0.982 ~ 1.000)입니다. WQL의 비도 두 모델 모두 범위가 1을 포함합니다.
- **Toto 2.0은 전체에서 4.6% 나아졌지만, 대부분은 변수를 더 넣은 것만으로 나온 변화입니다.** 같은 묶음의 변수를 넣으면 MASE의 비가 0.954(0.928 ~ 0.980), WQL의 비가 0.961(0.939 ~ 0.982)로 네 모델 가운데 유일하게 범위가 1 아래입니다. 그런데 순서를 섞은 변수만 넣어도 0.968(0.947 ~ 0.986), 다른 묶음의 변수로도 0.970(0.946 ~ 0.994)입니다. 같은 묶음과 순서를 섞은 변수를 직접 비교하면 0.986(0.967 ~ 1.004)로 범위가 1을 포함합니다. Toto 1.0은 순서를 섞은 변수에 반응하지 않았는데(1.000), Toto 2.0은 반응합니다. 이유는 확인하지 않았습니다.
- **Toto 2.0에서 시간 정보의 몫이 보이는 곳은 변수 4개를 넣은 구간입니다.** 같은 묶음과 순서를 섞은 변수의 MASE의 비가 이 구간에서 0.972(0.957 ~ 0.989)이고, 데이터셋으로는 `huawei_requests` 0.948(0.919 ~ 0.982), `boomlet` 0.989(0.980 ~ 0.996)입니다.
- **Chronos-3는 전체에서 차이가 있다고 말할 수 없고, 다른 묶음의 변수를 넣으면 나빠집니다.** 같은 묶음의 변수로 MASE의 비가 0.997(0.979 ~ 1.020)입니다. 다른 묶음의 변수로는 1.035(1.007 ~ 1.069)이고, 순서를 섞은 변수에는 반응하지 않습니다(1.006, 0.983 ~ 1.033). Toto 2.0과 달리 변수를 더 넣은 것만으로 나아지지 않습니다. 같은 묶음과 다른 묶음을 직접 비교하면 0.964(0.939 ~ 0.984)입니다.
- **Chronos-3가 나아진 곳은 변수 4개를 넣은 구간과 `huawei_requests`입니다.** 변수 4개를 넣은 구간의 MASE의 비가 0.966(0.941 ~ 0.991)이고, `huawei_requests`는 0.952(0.918 ~ 0.990)입니다. `huawei_requests`에서 같은 묶음과 순서를 섞은 변수를 직접 비교한 비도 0.952(0.917 ~ 0.988)여서 시간 정보의 몫으로 읽을 수 있습니다. 합성 시계열 점검에서는 관련 있는 변수를 넣었을 때 오차가 2.03에서 0.205로 줄었는데, 실제 데이터에서는 그만한 효과가 나오지 않았습니다.
- **Toto 1.0은 함께 넣은 변수의 시간 정보를 썼습니다.** 변수 4개를 넣은 구간(1,820개)의 MASE의 비가 같은 묶음 0.963(0.943 ~ 0.980)인데, 순서를 섞은 변수는 0.999(0.991 ~ 1.007), 다른 묶음은 1.003(0.982 ~ 1.025)입니다. 같은 묶음과 순서를 섞은 변수를 직접 비교하면 0.964(0.947 ~ 0.980)입니다. 데이터셋으로는 `bizitobs_l2c`(0.936, 0.892 ~ 0.976), `huawei_requests`(0.975, 0.954 ~ 0.995), `boomlet`(0.981, 0.973 ~ 0.989)에서 나온 차이입니다.
- **Toto 1.0의 `huawei_requests`에서는 다른 데이터센터의 변수도 같은 만큼 도움이 됐습니다.** 같은 묶음 0.976(0.956 ~ 0.996), 다른 묶음 0.978(0.956 ~ 0.999)이고, 순서를 섞으면 1.001(0.993 ~ 1.009)로 사라집니다. 다른 데이터센터의 같은 시각 값도 대상 변수와 상관이 있어서(0.26) 나온 결과로 읽습니다.
- **Moirai 1.1-R이 `huawei_requests`에서 얻은 16%는 함께 넣은 변수의 시간 정보에서 온 것이 아닙니다.** MASE의 비가 같은 묶음 0.837(0.791 ~ 0.883), 다른 묶음 0.848(0.807 ~ 0.890), 순서를 섞은 변수 0.835(0.784 ~ 0.889)로 같습니다. 같은 묶음과 순서를 섞은 변수의 비는 1.002(0.967 ~ 1.039)입니다. 시간 순서를 없애도 같은 만큼 나아지므로, 변수가 추가된 것 자체나 그 값의 크기가 예측을 바꾼 것입니다. 어느 쪽인지는 확인하지 않았습니다.
- **변수가 둘뿐인 묶음에서 Moirai 1.1-R과 Toto 1.0은 나아지지 않았습니다.** `bitbrains` 두 데이터셋은 네 모델 모두 비가 0.999 ~ 1.001입니다. `bizitobs_service`는 Toto 1.0의 MASE가 3.3% 나빠졌고(1.033, 1.015 ~ 1.052), 순서를 섞은 변수와 비교해도 나쁩니다(1.026, 1.009 ~ 1.046). Moirai 1.1-R은 이 데이터셋의 WQL이 18% 나빠졌는데(1.182, 1.090 ~ 1.280), 순서를 섞은 변수로도 1.224(1.068 ~ 1.420)여서 변수의 내용 때문이 아닙니다.
- **`bizitobs_service`에서 Toto 2.0은 Toto 1.0과 반대로 나아졌지만, 시간 정보 덕분이 아닙니다.** 같은 묶음의 변수로 MASE의 비가 0.944(0.891 ~ 0.992)인데, 순서를 섞은 변수로도 0.930(0.872 ~ 0.983)입니다.
- **예측 시간은 2.4 ~ 3.6배입니다.** Moirai 1.1-R은 139초에서 419초, Toto 1.0은 2,691초에서 7,580초, Toto 2.0은 11.2초에서 26.4초, Chronos-3는 513.7초에서 1,865.9초가 됐습니다.
- 위의 결과 표는 바꾸지 않았습니다. 변수의 상한은 처음에 8개로 정했는데, Toto 1.0이 8개에서 약 4.3시간으로 추정돼 조합당 3시간 기준에 따라 4개로 낮췄습니다. Moirai 1.1-R은 8개로도 실행했고 4개와 차이가 없었습니다(MASE의 비 0.995, 0.989 ~ 1.002).

이 결과를 읽을 때 주의할 점이 세 가지 있습니다.

- 범위를 데이터셋별, 대조별로 여러 개 냈습니다. 차이가 없어도 그 가운데 몇 개는 1을 벗어날 수 있으므로, 범위의 끝이 1에 가까운 것은 근거로 쓰지 않습니다.
- 변수의 개수는 데이터셋에 따라 정해집니다. "변수 4개를 넣은 구간"과 "변수 2개를 넣은 구간"의 차이가 개수 때문인지 데이터셋 때문인지는 가를 수 없습니다.
- 95% 범위는 평가 구간을 서로 독립으로 보고 다시 뽑아 구했습니다. 같은 시계열에서 나온 구간은 서로 닮아 있어 실제 범위는 이보다 넓을 수 있습니다.

데이터셋별, 변수 개수별 짝 비교는 [다변량 보고서](outputs/reports/multivariate.md)에, 모델별 해석은 [Moirai](src/tsfm_lab/models/moirai/README.md), [Toto 1.0](src/tsfm_lab/models/toto/README.md), [Toto 2.0](src/tsfm_lab/models/toto2/README.md), [Chronos-3](src/tsfm_lab/models/chronos3/README.md) 문서에 있습니다.

### 방법별 예측 그림

방법 12종과 크기만 다른 가중치 5종, 데이터셋 7종의 조합마다 그림이 하나씩 있습니다. Toto 2.0과 Chronos-3의 다른 크기는 그림을 만들지 않았습니다. 위치는 `outputs/figures/forecasts/<방법>/<데이터셋>.png`입니다. 같은 데이터셋이면 어느 방법의 그림이든 같은 구간 여섯 개를 같은 세로축으로 그리므로, 두 그림을 나란히 놓고 같은 자리의 칸끼리 비교할 수 있습니다.

| 방법 | 그림 |
|---|---|
| Seasonal Naive | [seasonal_naive/](outputs/figures/forecasts/seasonal_naive/) |
| Naive | [naive/](outputs/figures/forecasts/naive/) |
| AutoETS | [auto_ets/](outputs/figures/forecasts/auto_ets/) |
| AutoTheta | [auto_theta/](outputs/figures/forecasts/auto_theta/) |
| AutoARIMA | [auto_arima/](outputs/figures/forecasts/auto_arima/) |
| Chronos-Bolt | [chronos/](outputs/figures/forecasts/chronos/) |
| TimesFM 2.5 | [timesfm/](outputs/figures/forecasts/timesfm/) |
| Moirai 1.1-R | [moirai/](outputs/figures/forecasts/moirai/) |
| TTM r2 | [ttm/](outputs/figures/forecasts/ttm/) |
| Toto 1.0 | [toto/](outputs/figures/forecasts/toto/) |
| Toto 2.0 | [toto2/](outputs/figures/forecasts/toto2/) |
| Chronos-3 | [chronos3/](outputs/figures/forecasts/chronos3/) |
| Chronos-Bolt의 다른 크기 | [chronos-tiny/](outputs/figures/forecasts/chronos-tiny/), [chronos-mini/](outputs/figures/forecasts/chronos-mini/), [chronos-base/](outputs/figures/forecasts/chronos-base/) |
| Moirai 1.1-R의 다른 크기 | [moirai-base/](outputs/figures/forecasts/moirai-base/), [moirai-large/](outputs/figures/forecasts/moirai-large/) |

예시로 Toto 1.0이 `bizitobs_service`를 예측한 그림입니다. 회색이 과거, 검정이 실제 값, 파랑이 예측 중앙값, 연한 파랑이 80% 구간입니다.

![Toto 1.0의 bizitobs_service 예측 그림](outputs/figures/forecasts/toto/bizitobs_service.png)

그림을 읽을 때 알아 둘 점입니다.

- 예측 중앙값은 실제 값보다 매끄럽습니다. 중앙값은 "가장 그럴 법한 값"이어서, 언제 일어날지 알 수 없는 급등이나 수준 변화를 따라가지 않습니다. 이런 변화는 80% 구간의 폭으로 나타납니다.
- 칸에 적힌 MASE는 그 구간 하나의 값입니다. 데이터셋 전체 점수는 모든 구간의 평균이어서, 크게 틀린 소수 구간의 영향을 많이 받습니다.
- 값이 전혀 변하지 않는 구간은 그림에서 뺐습니다.

### 결과 파일

| 파일 | 내용 | 만드는 명령 |
|---|---|---|
| [outputs/reports/results.md](outputs/reports/results.md) | 데이터셋별 표와 실행 시간 | `evaluate` |
| [outputs/metrics/overall.csv](outputs/metrics/overall.csv) | 방법별 전체 점수 | `evaluate` |
| [outputs/metrics/datasets.csv](outputs/metrics/datasets.csv) | 방법 × 데이터셋 점수 | `evaluate` |
| [outputs/metrics/tasks.csv](outputs/metrics/tasks.csv) | 방법 × 과제의 MASE, WQL 원값 | `evaluate` |
| [outputs/metrics/overall_excluded.csv](outputs/metrics/overall_excluded.csv) | BOOMLET을 뺀 방법별 전체 점수 | `evaluate` |
| [outputs/figures/overall_scores.png](outputs/figures/overall_scores.png) | 전체 점수 막대 그림 | `plot_results` |
| [outputs/figures/dataset_scores.png](outputs/figures/dataset_scores.png) | 데이터셋별 점수 표 그림 | `plot_results` |
| [outputs/reports/sizes.md](outputs/reports/sizes.md) | 가중치 크기별 표, 짝 비교, 시드에 따른 흔들림 | `evaluate_sizes` |
| [outputs/metrics/sizes.csv](outputs/metrics/sizes.csv) | 크기별 전체 점수, 파라미터 수, 예측 시간 | `evaluate_sizes` |
| [outputs/metrics/sizes_pairs.csv](outputs/metrics/sizes_pairs.csv) | 두 크기의 점수 비와 95% 범위 | `evaluate_sizes` |
| [outputs/metrics/weights/](outputs/metrics/weights/) | 가중치별 파라미터 수와 리비전 | `describe_weights` |
| [outputs/figures/size_scores.png](outputs/figures/size_scores.png) | 파라미터 수와 상대 점수의 관계 | `plot_sizes` |
| [outputs/reports/contexts.md](outputs/reports/contexts.md) | 입력 길이별 표, 규약의 길이와의 짝 비교(전체, 주기 단위별), 예측 시간 | `evaluate_contexts` |
| [outputs/metrics/contexts.csv](outputs/metrics/contexts.csv) | 방법과 입력 길이별 전체 점수, 예측 시간 | `evaluate_contexts` |
| [outputs/metrics/contexts_datasets.csv](outputs/metrics/contexts_datasets.csv) | 방법, 입력 길이, 데이터셋별 점수 | `evaluate_contexts` |
| [outputs/metrics/contexts_pairs.csv](outputs/metrics/contexts_pairs.csv) | 두 입력 길이의 점수 비와 95% 범위 | `evaluate_contexts` |
| [outputs/figures/context_scores.png](outputs/figures/context_scores.png) | 입력 길이와 상대 점수의 관계 | `plot_contexts` |
| [outputs/reports/multivariate.md](outputs/reports/multivariate.md) | 다변량 입력의 표, 대상 변수만 넣은 결과와의 짝 비교(전체, 데이터셋별, 변수 개수별) | `evaluate_multivariate` |
| [outputs/metrics/multivariate.csv](outputs/metrics/multivariate.csv) | 방법과 넣은 변수의 종류별 전체 점수, 예측 시간 | `evaluate_multivariate` |
| [outputs/metrics/multivariate_datasets.csv](outputs/metrics/multivariate_datasets.csv) | 방법, 넣은 변수의 종류, 데이터셋별 점수 | `evaluate_multivariate` |
| [outputs/metrics/multivariate_pairs.csv](outputs/metrics/multivariate_pairs.csv) | 두 실행의 점수 비와 95% 범위 | `evaluate_multivariate` |
| [outputs/metrics/multivariate_correlation.csv](outputs/metrics/multivariate_correlation.csv) | 데이터셋과 넣은 변수의 종류별로, 대상 변수와 함께 넣은 변수의 상관계수 절댓값의 중앙값 | `evaluate_multivariate` |
| [outputs/figures/multivariate_ratios.png](outputs/figures/multivariate_ratios.png) | 다변량 입력의 점수 비와 95% 범위 | `plot_multivariate` |
| [outputs/figures/forecast_examples.png](outputs/figures/forecast_examples.png) | 데이터셋마다 평가 구간 하나의 실제 값과 예측 | `plot` |
| [outputs/figures/forecasts/](outputs/figures/forecasts/) | 방법 × 데이터셋마다 그림 하나. 평가 구간 여섯 개의 실제 값, 예측, 80% 구간, 구간별 MASE | `plot_forecasts` |

## 모델 추가하기

1. `src/tsfm_lab/models/<모델>/` 디렉토리를 만듭니다.
2. [docs/model-readme-template.md](docs/model-readme-template.md)의 목차대로 `README.md`를 씁니다. 논문, 코드, 가중치 주소와 라이선스를 반드시 적습니다.
3. 공통 예측 인터페이스를 구현한 `forecaster.py`(`build()` 함수 포함)와, 모델 전용 의존성을 적은 `requirements.txt`를 둡니다.
4. [configs/experiment.yaml](configs/experiment.yaml)의 `models`에 이름을 더합니다.
5. `--limit 8`로 래퍼가 도는지 확인한 뒤 전체 예측값을 만들고 평가를 다시 돌립니다.
6. 이 문서의 [대상 모델](#대상-모델) 표와 결과 표를 고칩니다.

## 라이선스와 출처

- 모델 가중치와 데이터셋의 사용 조건은 각각 다릅니다. 모델별 README에 적고, 가중치와 데이터는 이 저장소에 올리지 않습니다.
- 각 모델의 논문과 공식 코드는 모델별 README의 참고 문헌에 적습니다.
