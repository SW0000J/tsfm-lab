# TimesFM

TimesFM 2.5는 과거 값을 32개씩 묶은 패치(patch)로 받아, 디코더 전용 트랜스포머 20개 층을 통과시켜 다음 128개 시점의 예측값과 분위수를 내는 모델이다.

이 문서는 [공통 목차](../../../../docs/model-readme-template.md)를 따른다. 출처는 세 가지로 구분해 적는다.

- **코드 확인**: 설치된 `timesfm` 3.0.2의 `timesfm_2p5/`, `torch/`, `configs.py`를 읽어 확인한 내용
- **논문 기준**, **안내문 기준**: 논문이나 가중치 안내문에 적힌 내용으로, 이 저장소에서 따로 확인하지 않은 것
- **직접 실행**: 이 저장소의 실험으로 얻은 값

| 항목 | 내용 |
|---|---|
| 기관 | Google Research |
| 논문 | A decoder-only foundation model for time-series forecasting, Das 외, ICML(International Conference on Machine Learning) 2024, [arXiv:2310.10688](https://arxiv.org/abs/2310.10688) |
| 공식 코드 | [google-research/timesfm](https://github.com/google-research/timesfm) |
| 패키지 | `timesfm[torch]` (3.0.2) |
| 가중치 | [`google/timesfm-2.5-200m-pytorch`](https://huggingface.co/google/timesfm-2.5-200m-pytorch) |
| 파라미터 수 | 약 2억 3,100만 |
| 라이선스 | 코드와 가중치 모두 Apache-2.0 |
| 출력 | 분위수 예측 (0.1 ~ 0.9, 9개)과 별도 채널 1개 |

위 논문은 TimesFM 1.0을 다룬다. 2.5는 뼈대(패치 입력, 디코더 전용 구조, 입력보다 긴 출력 패치)는 같지만 층 구성과 출력 헤드가 다르고, 2.5만 다루는 논문은 없다. 그래서 아래 구조 해설은 코드를 기준으로 썼다.

## 용어

| 용어 | 원어 | 뜻 |
|---|---|---|
| 디코더 전용 | decoder-only | 인코더 없이, 각 위치가 자기보다 앞선 위치만 참조하는 트랜스포머 구조. GPT 계열 언어 모델과 같은 방식이다 |
| 인과 마스크 | causal mask | 각 위치가 뒤쪽 위치를 참조하지 못하게 막는 주의 연산의 제한 |
| 패치 | patch | 연속한 시점 여러 개를 하나로 묶은 입력 단위. 이 모델의 입력 패치는 32개 시점이다 |
| 출력 패치 | output patch | 토큰 하나가 예측하는 시점의 묶음. 이 모델은 128개 시점으로, 입력 패치보다 4배 길다 |
| 누적 통계 정규화 | running statistics normalization | 각 패치를 그 패치까지의 모든 값으로 구한 평균·표준편차로 바꾸는 처리 |
| RevIN | Reversible Instance Normalization | 입력을 시계열별 평균·표준편차로 정규화하고, 출력에서 같은 값으로 되돌리는 처리 |
| 회전 위치 인코딩 | RoPE (Rotary Position Embedding) | 주의 연산의 질의·키 벡터를 위치에 따라 회전시켜 위치 정보를 넣는 방식 |
| RMSNorm | Root Mean Square Normalization | 벡터를 원소 제곱 평균의 제곱근으로 나누는 정규화 층 |
| Swish (SiLU) | Sigmoid Linear Unit | 입력에 그 입력의 시그모이드를 곱하는 활성화 함수 |
| 잔차 블록 | residual block | 입력을 여러 층에 통과시킨 결과에 입력을 따로 변환한 값을 더하는 구조 |
| KV 캐시 | key-value cache | 이미 계산한 위치의 키·값 벡터를 저장해 두고, 새 위치만 계산하는 기법 |
| 자기회귀 | autoregressive | 예측한 값을 다시 입력에 붙여 다음 값을 예측하는 방식 |
| 연속 분위수 헤드 | continuous quantile head | 최대 1,024개 시점의 분위수를 자기회귀 없이 한 번에 내는 출력 층 |
| 분위수 교차 | quantile crossing | 낮은 분위수의 예측값이 높은 분위수의 예측값보다 커지는 현상 |
| 부호 반전 불변성 | flip invariance | 입력의 부호를 뒤집으면 예측의 부호만 뒤집히는 성질 |

## 입력 처리

코드 확인 내용이다. 모델에 들어가기 전의 처리와 모델 안의 처리로 나뉜다.

**모델에 들어가기 전**

1. **결측값**: 맨 앞의 NaN은 잘라 낸다. 중간의 NaN은 앞뒤 값으로 선형 보간한다.
2. **길이 맞춤**: `max_context`보다 길면 마지막 `max_context`개만 쓴다. 짧으면 앞쪽을 0으로 채우고 그 자리를 마스크로 표시한다. `max_context`는 32의 배수로 올림한다.
3. **입력 전체 정규화 (선택)**: `normalize_inputs`를 켜면 입력 전체의 평균과 표준편차로 정규화하고 출력에서 되돌린다. 이때 앞쪽에 채운 0도 통계에 들어간다.

**모델 안**

1. **패치 분할**: 32개 시점씩 겹치지 않게 자른다.
2. **누적 통계 정규화**: 각 패치를 처음부터 그 패치까지의 관측값으로 구한 평균·표준편차로 정규화한다. 뒤쪽 패치의 값은 앞쪽 패치의 정규화에 쓰이지 않는다. 인과 마스크와 같은 원칙이다.
3. **토큰 만들기**: 패치마다 값 32개와 마스크 32개를 이어 붙인 64개 숫자를 잔차 블록(64→1,280→1,280, Swish)에 넣어 1,280차원 벡터로 바꾼다.

주기(frequency) 정보는 입력으로 받지 않는다. `forecast`와 `forward` 어디에도 주기 인자가 없다. TimesFM 1.0과 2.0에 있던 주기 입력이 2.5에는 없다.

이 저장소의 평가 규약(입력 512개 시점)에서는 토큰 16개가 만들어진다.

## 모델 구조

코드 확인 내용이다. 모델 정의의 값은 다음과 같다.

| 항목 | 값 |
|---|---|
| 층 수 | 20 |
| 모델 차원 | 1,280 |
| 주의 헤드 수 | 16 (헤드당 80차원) |
| 순방향 층 차원 | 1,280 |
| 활성화 함수 | Swish |
| 정규화 층 | RMSNorm |
| 입력 패치 길이 | 32 |
| 출력 패치 길이 | 128 |
| 연속 분위수 헤드의 출력 길이 | 1,024 |
| 최대 입력 길이 | 16,384 |
| 분위수 | 0.1, 0.2, …, 0.9 |

각 층의 동작은 다음과 같다.

1. **주의 연산**: 인과 마스크를 적용해 각 토큰이 자기와 앞선 토큰만 참조한다. 앞쪽에 채운 패치는 참조 대상에서 뺀다.
2. **위치 정보**: 회전 위치 인코딩을 질의와 키에 적용한다. 위치 번호는 채운 패치를 뺀 뒤부터 세므로, 실제 값이 있는 첫 패치가 0번이다.
3. **정규화**: 주의 연산과 순방향 층 각각의 앞과 뒤에 RMSNorm을 둔다. 질의와 키에도 헤드별로 RMSNorm을 적용한다.
4. **순방향 층**: 선형 층, Swish, 선형 층 순서다.

드롭아웃은 없고, 마지막 층 뒤에 따로 두는 정규화 층도 없다.

## 출력

코드 확인 내용이다. 출력 헤드가 두 개다.

| 헤드 | 토큰 하나가 내는 것 | 쓰이는 곳 |
|---|---|---|
| 점 예측 헤드 | 128개 시점 × 채널 10개 | 기본 예측과 자기회귀 |
| 연속 분위수 헤드 | 1,024개 시점 × 채널 10개 | 마지막 토큰에서만 계산. 분위수의 폭을 구하는 데 쓴다 |

- **채널 10개의 구성**: 1~9번이 분위수 0.1~0.9다. 0번은 분위수가 아닌 별도 채널이고, 안내문은 평균(mean)이라고 적는다. 코드에는 0번의 의미를 적은 주석이 없다.
- **점 예측**: `forecast`가 첫 번째로 돌려주는 값은 5번 채널, 즉 0.5 분위수(중앙값)다.
- **128개 시점보다 긴 예측**: 자기회귀로 만든다. 직전에 낸 128개 시점의 5번 채널을 32개씩 패치 4개로 나눠 다시 입력한다. 앞서 계산한 토큰은 KV 캐시에 있어 다시 계산하지 않는다.
- **연속 분위수 헤드를 켠 경우**: 중앙값은 점 예측 헤드의 값을 그대로 쓰고, 나머지 분위수는 "연속 분위수 헤드가 낸 그 분위수와 중앙값의 차이"를 점 예측 헤드의 중앙값에 더해 만든다. 분위수를 자기회귀 없이 얻는 경로다. 예측 길이 1,024까지만 쓸 수 있다.

예측 설정(`ForecastConfig`)의 옵션은 다음과 같다. 기본값이 결과에 영향을 주는 항목이 있다.

| 옵션 | 기본값 | 하는 일 |
|---|---|---|
| `max_context` | 0 | 입력 길이의 상한. 32의 배수로 올림한다 |
| `max_horizon` | 0 | 예측 길이의 상한. 128의 배수로 올림한다. 요청 길이와 무관하게 항상 이 길이까지 계산한 뒤 자른다 |
| `normalize_inputs` | 끔 | 입력 전체를 평균·표준편차로 정규화하고 출력에서 되돌린다 |
| `use_continuous_quantile_head` | 끔 | 위에서 설명한 방식으로 분위수를 만든다 |
| `fix_quantile_crossing` | 끔 | 중앙값에서 바깥쪽으로 가면서 분위수의 순서가 뒤집힌 곳을 고친다 |
| `force_flip_invariance` | **켬** | 부호를 뒤집은 입력으로 한 번 더 예측해 두 결과를 평균한다. 계산이 두 번이 된다 |
| `infer_is_positive` | **켬** | 입력이 전부 0 이상이면 예측값을 0 아래로 내려가지 않게 자른다 |

이 저장소의 예측 길이는 최대 60이므로 모든 예측이 자기회귀 없이 끝난다.

## 사전학습

- **학습 데이터 (안내문 기준)**: GiftEvalPretrain, 위키미디어 페이지뷰(Wikimedia Pageviews), 구글 트렌드(Google Trends) 검색어, 합성·증강 데이터다.
- **학습 목표**: 설치된 패키지에는 추론 코드만 있어 2.5의 학습 손실은 확인하지 못했다. 1.0은 점 예측에 평균 제곱 오차, 분위수 헤드에 분위수 손실을 쓴다(논문 기준).
- **평가 데이터와의 중복**: GiftEvalPretrain은 GIFT-Eval 평가 데이터와 겹치지 않게 만든 사전학습 묶음이다. 이 저장소의 Bitbrains와 BizITObs는 GIFT-Eval 평가 데이터에서 가져왔다. Huawei와 BOOMLET은 안내문의 목록에 없다. 다만 "합성·증강 데이터"의 세부 내용은 공개되지 않아 전부를 확인한 것은 아니다.

## 제약

| 항목 | 내용 |
|---|---|
| 최대 입력 길이 | 16,384개 시점 |
| 예측 길이 | 입력 길이와 합쳐 16,384 이하. 연속 분위수 헤드를 쓰면 1,024 이하 |
| 다변량 | 지원하지 않는다. 변수마다 따로 예측한다 |
| 공변량 | 모델 자체는 지원하지 않는다 |
| 주기 | 제한 없음. 주기 정보를 입력으로 받지 않는다 |
| 결측값 | 중간의 NaN은 선형 보간으로 채워진다. 모델은 그 자리가 결측이었는지 알지 못한다 |

## 이 저장소에서 쓰는 방법

모델 전용 환경을 만들고 예측값을 저장한다. 저장소 루트에서 실행한다.

```shell
uv venv --python 3.12 .venv-timesfm
uv pip install --python .venv-timesfm/Scripts/python.exe -e . -r src/tsfm_lab/models/timesfm/requirements.txt
.venv-timesfm/Scripts/python.exe -m tsfm_lab.experiments.run_forecast --model timesfm
```

Linux와 macOS에서는 `.venv-timesfm/bin/python`을 쓴다. 가중치는 처음 실행할 때 Hugging Face 캐시(저장소 밖)에 내려받는다.

래퍼([forecaster.py](forecaster.py))가 하는 일은 다음과 같다.

- `TimesFM_2p5_200M_torch.forecast`를 쓴다. 호출 전에 최대 입력 길이와 예측 길이를 `ForecastConfig`로 지정해 `compile`해야 한다.
- `normalize_inputs`, `use_continuous_quantile_head`, `fix_quantile_crossing`을 켰다. `force_flip_invariance`와 `infer_is_positive`는 기본값(켬)을 그대로 뒀다.
- 출력의 마지막 축 10칸 중 1~9번(분위수 0.1~0.9)만 쓴다.

알아 둘 점이 두 가지 있다.

- `infer_is_positive`가 켜져 있어, 과거 값이 전부 0 이상인 시계열은 예측값이 0 아래로 내려가지 않는다. CPU 사용률이나 요청 수처럼 음수가 없는 클라우드 메트릭이 여기에 해당한다. 이 처리가 점수에 준 영향은 따로 측정하지 않았다. 다른 세 모델의 래퍼에는 이런 처리가 없다.
- 설치한 패키지 버전(3.0.2)은 2.5와 3.0 가중치만 지원한다. 2.0 이하 가중치는 이 버전으로 불러올 수 없다.

확인한 환경은 Windows 11, CPU(GPU 없음), Python 3.12다. 설치하면서 고친 것은 없다.

## 결과

직접 실행 결과다. 값은 Seasonal Naive 대비 상대 점수이고 1보다 작으면 Seasonal Naive보다 정확하다.

| 데이터셋 | 상대 MASE | 상대 WQL |
|---|---:|---:|
| 전체 (기하평균) | 0.676 | 0.420 |
| huawei_requests | 0.830 | 0.754 |
| bitbrains_fast_storage | 0.681 | 0.421 |
| bitbrains_rnd | 0.920 | 0.375 |
| bizitobs_l2c | 0.229 | 0.230 |
| bizitobs_service | 1.019 | 0.443 |
| bizitobs_application | 0.912 | 0.394 |
| boomlet | 0.584 | 0.480 |

네 모델 가운데 전체 상대 MASE와 상대 WQL이 모두 가장 낮다. 평가 구간 4,290개를 CPU에서 726초에 예측했다(구간당 약 169밀리초). 네 모델 가운데 가장 느리다. 파라미터가 가장 많고, 부호를 뒤집어 두 번 계산하는 기본 설정을 쓴다. 전체 비교는 [outputs/reports/results.md](../../../../outputs/reports/results.md)에 있다.

## 다른 모델과의 차이

| 항목 | TimesFM 2.5 | Chronos-Bolt | Moirai 1.1-R | TTM r2 |
|---|---|---|---|---|
| 뼈대 | 디코더 전용 트랜스포머 | 인코더-디코더 트랜스포머 | 인코더 전용 트랜스포머 | 주의 연산이 없는 MLP 혼합 구조 |
| 입력 패치 길이 | 32 | 16 | 8 ~ 128 중 선택 | 64 |
| 값의 크기 조정 | 패치별 누적 통계 | 입력 전체의 평균·표준편차 | 입력 전체의 평균·표준편차 | 입력 전체의 평균·표준편차 |
| 긴 예측 | 128개 시점씩 자기회귀 | 64개 시점씩 자기회귀 | 한 번에 전체 | 고정 길이(96)까지만 |
| 확률 예측 방식 | 분위수를 직접 출력 | 분위수를 직접 출력 | 혼합 분포의 파라미터를 내고 표본 추출 | 없음 (점 예측) |
| 이 저장소에서 쓴 크기 | 2억 3,100만 | 4,770만 | 1,380만 | 81만 |

각 모델의 자세한 내용은 [Chronos](../chronos/README.md), [Moirai](../moirai/README.md), [TTM](../ttm/README.md) 문서에 있다.

## 참고 문헌

- Das, A. 외. A decoder-only foundation model for time-series forecasting. ICML, 2024. [arXiv:2310.10688](https://arxiv.org/abs/2310.10688)
- Su, J. 외. RoFormer: Enhanced Transformer with Rotary Position Embedding. 2021. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) (회전 위치 인코딩)
- Kim, T. 외. Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift. ICLR(International Conference on Learning Representations), 2022. (RevIN)
- 공식 코드: [google-research/timesfm](https://github.com/google-research/timesfm)
- 가중치와 안내문: [google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch)
