# 베이스라인

TSFM(Time-Series Foundation Model)과 비교할 기준 방법 다섯 가지다. 모두 사전학습이 없고, 예측할 시계열의 과거 값만으로 예측한다. 이 저장소의 모든 지표는 이 가운데 Seasonal Naive의 점수로 나눈 상대 점수로 비교한다.

출처는 세 가지로 구분해 적는다.

- **코드 확인**: 이 저장소의 [forecasters.py](forecasters.py)에 구현한 내용
- **문헌 기준**: 교재, 논문, 패키지 문서에 적힌 내용으로, 패키지 코드를 직접 읽어 확인하지 않은 것
- **직접 실행**: 이 저장소의 실험으로 얻은 값

| 방법 | 하는 일 | 시계열마다 적합 | 구현 |
|---|---|---|---|
| Seasonal Naive | 한 주기 전의 값을 그대로 예측값으로 쓴다 | 없음 | 직접 구현 |
| Naive | 마지막 값을 그대로 예측값으로 쓴다 | 없음 | 직접 구현 |
| AutoETS | 수준·추세·계절 성분을 지수평활로 추정한다 | 필요 | `statsforecast` 2.0.1 |
| AutoTheta | 계절 성분을 뺀 뒤 추세선과 지수평활을 결합한다 | 필요 | `statsforecast` 2.0.1 |
| AutoARIMA | 차분, 자기회귀, 이동평균의 차수를 자동으로 고른다 | 필요 | `statsforecast` 2.0.1 |

## 용어

| 용어 | 원어 | 뜻 |
|---|---|---|
| 베이스라인 | baseline | 새 방법이 넘어야 할 기준이 되는 단순한 방법 |
| 주기 | season length | 같은 패턴이 반복되는 시점 수. 5분 간격 데이터의 하루 주기는 288이다 |
| 적합 | fitting | 시계열 하나의 과거 값으로 모형의 계수를 추정하는 일 |
| 지역 모형 | local model | 시계열마다 따로 적합하는 모형. 이 문서의 통계 방법이 모두 여기에 해당한다 |
| 전역 모형 | global model | 여러 시계열로 한 번 학습해 모든 시계열에 쓰는 모형. TSFM이 여기에 해당한다 |
| ETS | Error, Trend, Seasonality | 오차·추세·계절 성분의 조합으로 정의하는 지수평활 모형군 |
| 지수평활 | exponential smoothing | 최근 값에 큰 가중치를, 오래된 값에 작은 가중치를 주어 평균하는 방법 |
| ARIMA | AutoRegressive Integrated Moving Average | 차분한 시계열을 자신의 과거 값과 과거 오차의 선형 결합으로 나타내는 모형 |
| 차분 | differencing | 이웃한 값의 차이를 구해 추세를 없애는 처리 |
| 세타 방법 | Theta method | 시계열의 굴곡을 조절한 선 두 개를 따로 예측해 결합하는 방법 |
| 계절 분해 | seasonal decomposition | 시계열에서 주기마다 반복되는 성분을 분리하는 처리 |
| AICc | corrected Akaike Information Criterion | 모형의 적합도와 계수 개수를 함께 따져 모형을 고르는 기준 |
| 예측 구간 | prediction interval | 실제 값이 정해진 확률로 들어갈 것으로 보는 범위. 80% 구간의 양 끝이 0.1과 0.9 분위수다 |
| 잔차 | residual | 모형이 맞추지 못한 부분. 실제 값에서 모형의 값을 뺀 것 |

## 방법별 동작

### Seasonal Naive

코드 확인 내용이다.

- **점 예측**: 예측할 시점에서 정확히 한 주기 전의 값을 가져온다. 예측 길이가 주기보다 길면 마지막 한 주기를 반복한다.
- **분위수**: 과거에서 "한 주기 떨어진 두 값의 차이"를 모두 구해 그 표준편차를 잰다. 점 예측을 중심으로 정규분포를 가정해 분위수를 만든다. 예측이 주기를 한 번 넘길 때마다 폭을 넓힌다.
- **과거가 한 주기보다 짧으면** Naive와 같게 동작한다.

지표의 기준으로 쓰는 이유는 두 가지다. 계수를 추정하지 않아 결과가 구현에 따라 달라지지 않고, 주기가 뚜렷한 데이터에서는 이 방법만으로도 오차가 작다.

### Naive

코드 확인 내용이다.

- **점 예측**: 마지막 값을 예측 구간 전체에 그대로 쓴다.
- **분위수**: 이웃한 두 값의 차이의 표준편차를 재고, 예측 시점이 멀어질수록 폭을 넓힌다.

주기가 없거나 불규칙한 데이터에서는 Seasonal Naive보다 나을 수 있다.

### AutoETS

문헌 기준 내용이다.

- 시계열을 수준(현재의 평균적인 높이), 추세(오르내리는 기울기), 계절(주기마다 반복되는 변동) 성분으로 나누고, 각 성분을 지수평활로 갱신한다.
- 성분마다 "없음, 더하는 방식, 곱하는 방식" 가운데 무엇을 쓸지에 따라 여러 모형이 나온다. AutoETS는 가능한 조합을 모두 적합하고 AICc가 가장 작은 것을 고른다.
- 예측 구간은 고른 모형의 오차 분산에서 계산한다.

### AutoTheta

문헌 기준 내용이다.

- 먼저 계절 성분이 있는지 검정하고, 있으면 계절 분해로 분리한다.
- 계절 성분을 뺀 시계열로 선 두 개를 만든다. 하나는 굴곡을 모두 없앤 직선(장기 추세)이고, 다른 하나는 굴곡을 두 배로 키운 선(단기 변동)이다.
- 직선은 그대로 연장하고, 굴곡을 키운 선은 단순 지수평활로 예측한 뒤 둘을 결합한다. 마지막에 계절 성분을 되돌린다.
- AutoTheta는 세타 방법의 변형 네 가지(표준, 최적화, 동적, 동적 최적화)를 적합해 오차가 가장 작은 것을 고른다.

### AutoARIMA

문헌 기준 내용이다.

- 단위근 검정으로 차분 횟수를 정해 추세를 없앤다.
- 차분한 시계열을 "자신의 과거 값 몇 개"(자기회귀)와 "과거 예측 오차 몇 개"(이동평균)의 선형 결합으로 나타낸다.
- 두 차수의 조합을 단계적으로 바꿔 가며 적합하고 AICc가 가장 작은 것을 고른다(Hyndman-Khandakar 알고리즘).
- 계절 ARIMA는 주기만큼 떨어진 값에도 같은 구조를 적용한다. 주기가 길면 계산 시간이 급격히 늘어난다.

## 이 저장소의 설정

코드 확인 내용이다.

**입력 길이는 2,048개 시점이다.** TSFM(512개)보다 길게 준다. 5분 간격 데이터의 하루 주기가 288이고, 계절 성분을 추정하려면 두 주기 이상이 필요하기 때문이다. 그래서 베이스라인과 TSFM은 같은 길이의 과거를 본 것이 아니다.

**주기는 데이터의 시간 간격으로 정한다.** GluonTS의 기본값과 같다.

| 시간 간격 | 한 주기의 뜻 | 주기 (시점 수) |
|---|---|---:|
| 10초 | 1시간 | 360 |
| 1분 | 하루 | 1,440 |
| 5분 | 하루 | 288 |
| 30분 | 하루 | 48 |
| 1시간 | 하루 | 24 |

**통계 방법은 계절 성분을 쓰는 조건이 방법마다 다르다.**

| 조건 | AutoETS | AutoTheta | AutoARIMA |
|---|---|---|---|
| 과거가 두 주기보다 짧다 (1분 간격) | 비계절 | 비계절 | 비계절 |
| 주기가 24 이하 (1시간 간격) | 계절 | 계절 | 계절 |
| 주기가 24 초과 (10초, 5분, 30분 간격) | 비계절 | **계절** | 비계절 |

- AutoETS는 패키지가 24를 넘는 주기의 계절 성분을 다루지 못한다.
- AutoARIMA는 주기가 긴 계절 모형이 CPU에서 시계열 하나에 몇 분씩 걸려 비계절로 적합했다.
- 그 결과 **10초·5분·30분 간격 데이터에서 계절 성분을 쓴 통계 방법은 AutoTheta뿐이다.** 일곱 데이터셋 모두 이 간격의 시계열을 포함한다. 아래 결과에서 AutoTheta가 AutoETS·AutoARIMA보다 크게 앞서는 것에는 방법 자체의 차이와 이 설정의 차이가 섞여 있다.

**분위수는 예측 구간에서 가져온다.** 0.1과 0.9 분위수는 80% 구간의 양 끝, 0.2와 0.8은 60% 구간의 양 끝이다. 0.5 분위수 자리에는 점 예측을 넣는다.

**적합이 실패하면** 마지막 값을 점 예측으로 쓰고 Naive와 같은 방식으로 분위수를 만든다. 이번 실행의 로그에는 실패 기록이 없다.

## 결과

직접 실행 결과다. 값은 Seasonal Naive 대비 상대 점수이고 1보다 작으면 Seasonal Naive보다 정확하다.

**상대 MASE (점 예측)**

| 데이터셋 | Naive | AutoETS | AutoTheta | AutoARIMA |
|---|---:|---:|---:|---:|
| 전체 (기하평균) | 0.962 | 1.047 | 0.633 | 0.925 |
| huawei_requests | 1.743 | 1.715 | 1.025 | 1.734 |
| bitbrains_fast_storage | 1.205 | 1.578 | 1.007 | 0.964 |
| bitbrains_rnd | 1.171 | 1.051 | 0.986 | 0.962 |
| bizitobs_l2c | 0.213 | 0.195 | 0.215 | 0.214 |
| bizitobs_service | 1.404 | 1.724 | 0.580 | 1.463 |
| bizitobs_application | 1.116 | 1.727 | 0.419 | 1.429 |
| boomlet | 0.927 | 0.833 | 0.763 | 0.809 |

**상대 WQL (확률 예측)**

| 데이터셋 | Naive | AutoETS | AutoTheta | AutoARIMA |
|---|---:|---:|---:|---:|
| 전체 (기하평균) | 0.783 | 발산 | 0.501 | 0.665 |
| huawei_requests | 2.319 | 1.771 | 1.269 | 1.541 |
| bitbrains_fast_storage | 0.744 | 발산 | 0.767 | 0.641 |
| bitbrains_rnd | 0.614 | 발산 | 0.585 | 0.551 |
| bizitobs_l2c | 0.229 | 0.208 | 0.231 | 0.223 |
| bizitobs_service | 0.663 | 2.131 | 0.299 | 0.702 |
| bizitobs_application | 0.662 | 0.929 | 0.218 | 0.896 |
| boomlet | 1.701 | 0.904 | 0.925 | 0.757 |

**예측 시간** (평가 구간 4,290개, CPU)

| 방법 | 합계 | 구간당 |
|---|---:|---:|
| Seasonal Naive, Naive | 0.2초 | 0.1밀리초 미만 |
| AutoETS | 527초 | 약 123밀리초 |
| AutoTheta | 8,490초 | 약 2.0초 |
| AutoARIMA | 20,609초 | 약 4.8초 |

AutoTheta와 AutoARIMA는 데이터셋 일곱 개를 동시에 실행해 CPU를 나눠 썼다. 그래서 위 시간은 단독으로 실행할 때보다 길게 나온 값이다.

읽을 때 알아 둘 점이다.

- **AutoTheta가 점 예측에서 Chronos-3를 뺀 TSFM 여섯 종보다 낮다.** 전체 상대 MASE가 0.633으로 Toto 2.0(0.637), TimesFM 2.5(0.676)보다 낮다. Chronos-3(0.599)만 더 낮다. `bizitobs_service`와 `bizitobs_application` 두 데이터셋의 차이가 크다. 다만 AutoTheta는 TSFM의 네 배 길이의 과거를 봤다.
- **AutoETS의 WQL이 Bitbrains에서 발산했다.** 분위수 예측값이 실제 값의 범위를 크게 벗어났다. 곱하는 방식의 모형이 골라졌을 때 예측 구간이 급격히 넓어지는 경우로 추정하지만, 어떤 모형이 골라졌는지는 확인하지 않았다. 점 예측은 정상 범위다.
- **`huawei_requests`에서는 Naive, AutoETS, AutoARIMA가 모두 1.7 안팎이다.** 세 방법 모두 이 데이터(5분 간격)에서 하루 주기를 쓰지 않았다. 하루 주기를 쓴 Seasonal Naive와 AutoTheta가 훨씬 낮다.
- **`bizitobs_l2c`는 모든 방법이 0.2 안팎이다.** Seasonal Naive의 오차가 커서 생긴 값이다.

### 입력 길이별 결과

통계 베이스라인의 규약은 과거 값 2,048개다. TSFM(512개)보다 네 배 길다. 이 차이가 결과에 주는 영향을 보려고, 점 예측 점수가 가장 낮았던 AutoTheta를 512개와 1,024개로도 실행했다. 평가 구간, 기준 방법, MASE의 분모는 메인 결과와 같다. 주기 단위별 값과 데이터셋별 값은 [입력 길이별 보고서](../../../outputs/reports/contexts.md)와 `outputs/metrics/contexts_datasets.csv`에 있다.

| 입력 길이 | 상대 MASE | 상대 WQL | 2,048 대비 MASE의 비 | 2,048 대비 WQL의 비 | 구간당 예측 시간 (CPU) |
|---:|---:|---:|---|---|---:|
| 512 | 0.935 | 0.658 | 1.477 (1.382 ~ 1.554) | 1.314 (1.206 ~ 1.416) | 52.5밀리초 |
| 1,024 | 0.639 | 0.488 | 1.010 (0.993 ~ 1.031) | 0.973 (0.937 ~ 1.010) | 237.8밀리초 |
| 2,048 (규약의 길이) | 0.633 | 0.501 | 기준 | 기준 | 1.98초 |

비는 그 입력 길이의 전체 점수를 규약의 길이로 낸 전체 점수로 나눈 값이고, 1보다 작으면 그 입력 길이가 더 정확하다. 괄호 안은 평가 구간을 2,000번 다시 뽑아 구한 95% 범위다.

![입력 길이와 상대 점수의 관계](../../../outputs/figures/context_scores.png)

- **512개만 넣으면 AutoTheta의 점수가 크게 오른다.** 상대 MASE가 0.633에서 0.935로, 상대 WQL이 0.501에서 0.658로 오른다. 2,048개와 비교한 MASE의 비는 1.477(1.382 ~ 1.554)이다.
- **1,024개와 2,048개는 차이가 없다.** MASE의 비가 1.010(0.993 ~ 1.031)으로 범위가 1을 포함한다.
- **차이는 10초 단위 데이터에서 나온다.** 10초 단위 구간만 묶으면 512개의 MASE 비가 1.963(1.697 ~ 2.143)이다. 상대 MASE가 `bizitobs_application`에서 0.419 → 1.125, `bizitobs_service`에서 0.580 → 1.420이다. 메인 결과에서 AutoTheta가 앞선 바로 그 두 데이터셋이다. 이 데이터의 한 주기는 360개여서 512개에는 주기가 두 번 들어가지 않는다. 이것이 원인인지는 따로 확인하지 않았다. `huawei_requests`(5분 단위)도 1.025에서 1.777로 올랐다.
- **입력 길이를 512개로 맞추면 AutoTheta(0.935)는 TSFM 일곱 개 모두보다 점수가 높다.** 메인 결과에서 AutoTheta가 점 예측 1위인 것은 입력 길이가 달랐기 때문이다. 길이를 맞춘 순위는 [docs/model-comparison.md](../../../docs/model-comparison.md)의 "입력 길이를 바꿔 본 결과"에 있다.
- 예측 시간은 512개 225초, 1,024개 1,020초, 2,048개 8,490초다. 다른 실행과 겹친 값이 섞여 있을 수 있어 자릿수만 참고한다.

## 제약

| 항목 | 내용 |
|---|---|
| 다변량 | 지원하지 않는다. 변수마다 따로 적합한다 |
| 공변량 | 이 저장소의 설정에서는 쓰지 않는다 |
| 결측값 | 데이터를 읽을 때 앞뒤 값으로 채운 뒤 넣는다 |
| 계산 비용 | 시계열마다, 평가 구간마다 다시 적합한다. 시계열 수에 비례해 늘어난다 |
| 긴 주기 | AutoETS와 AutoARIMA는 24를 넘는 주기를 비계절로 처리했다 |

## 실행 방법

공통 환경에서 실행한다. 모델 전용 환경이 필요 없다.

```shell
uv run python -m tsfm_lab.experiments.run_forecast --model seasonal_naive
uv run python -m tsfm_lab.experiments.run_forecast --model naive
uv run python -m tsfm_lab.experiments.run_forecast --model auto_ets
uv run python -m tsfm_lab.experiments.run_forecast --model auto_theta
uv run python -m tsfm_lab.experiments.run_forecast --model auto_arima
```

`--datasets <이름>`을 붙이면 데이터셋 하나만 실행한다. AutoTheta와 AutoARIMA는 데이터셋마다 따로 띄워 동시에 실행하면 전체 시간이 줄어든다.

## TSFM과의 차이

| 항목 | 통계 베이스라인 | TSFM |
|---|---|---|
| 학습 | 없음. 예측할 때마다 그 시계열에 적합한다 | 대규모 데이터로 미리 학습한 가중치를 쓴다 |
| 다른 시계열의 정보 | 쓰지 않는다 | 사전학습으로 배운 패턴을 쓴다 |
| 주기 정보 | 사람이 주기를 지정해야 한다 | 이 저장소의 네 모델은 주기를 입력으로 받지 않는다 |
| 예측 한 번의 비용 | 적합이 필요해 시계열마다 수 밀리초에서 수 초 | 모델 계산 한 번. 여러 시계열을 묶어 처리한다 |
| 필요한 자원 | CPU만으로 충분하다 | 모델이 크면 GPU가 있어야 빠르다 |
| 예측 구간 | 모형의 가정(주로 정규분포)에서 계산한다 | 분위수나 분포를 직접 학습한다 |

## 참고 문헌

- Hyndman, R. J., Athanasopoulos, G. Forecasting: Principles and Practice, 3판. OTexts, 2021. [otexts.com/fpp3](https://otexts.com/fpp3/) (Naive, ETS, ARIMA, 예측 구간)
- Hyndman, R. J., Khandakar, Y. Automatic Time Series Forecasting: The forecast Package for R. Journal of Statistical Software, 2008. (AutoETS, AutoARIMA의 모형 선택 절차)
- Assimakopoulos, V., Nikolopoulos, K. The theta model: a decomposition approach to forecasting. International Journal of Forecasting, 2000. (세타 방법)
- Fiorucci, J. A. 외. Models for optimising the theta method and their relationship to state space models. International Journal of Forecasting, 2016. (세타 방법의 변형 네 가지)
- 구현: [Nixtla/statsforecast](https://github.com/Nixtla/statsforecast) 2.0.1
