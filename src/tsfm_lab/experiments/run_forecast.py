"""모델 하나로 예측값을 만들어 `outputs/predictions/<모델>/<데이터셋>.npz`에 저장한다.

지표는 여기서 계산하지 않는다. 모델 전용 환경에서 돌릴 수 있게 공통 의존성만 쓴다.

실행: python -m tsfm_lab.experiments.run_forecast --model chronos
      python -m tsfm_lab.experiments.run_forecast --model moirai-base
      python -m tsfm_lab.experiments.run_forecast --model moirai --seed 1

`--seed`를 주면 `outputs/predictions/<모델>@seed<시드>/`에 저장한다. 표본을 뽑는 모델에서
시드에 따라 점수가 얼마나 달라지는지 잴 때 쓴다.
"""

import argparse
import json
import platform
import time
from collections import defaultdict
from datetime import UTC, datetime
from importlib import metadata

import numpy as np

from tsfm_lab.common.data import (
    Window,
    dataset_names,
    load_dataset,
    load_yaml,
    make_windows,
    season_of,
)
from tsfm_lab.common.interface import ForecastRequest, build_forecaster
from tsfm_lab.common.paths import PREDICTION_DIR
from tsfm_lab.common.weights import cached_revision, count_parameters

PACKAGES = [
    "torch",
    "transformers",
    "numpy",
    "chronos-forecasting",
    "timesfm",
    "uni2ts",
    "granite-tsfm",
    "toto-ts",
    "statsforecast",
]


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for package in PACKAGES:
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return out


def collect_windows(dataset: str, cfg: dict) -> list[Window]:
    windows: list[Window] = []
    for series in load_dataset(dataset, cfg):
        windows.extend(make_windows(series, cfg))
    return windows


def forecast_dataset(forecaster, dataset: str, cfg: dict, limit: int | None) -> dict:
    quantiles = np.asarray(cfg["quantiles"], dtype=np.float64)
    length = cfg[
        "context_length" if forecaster.kind == "tsfm" else "baseline_context_length"
    ]
    windows = collect_windows(dataset, cfg)
    if limit:
        windows = windows[:limit]

    # 주기와 예측 길이가 같은 구간끼리 묶어 한 번에 예측한다.
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i, window in enumerate(windows):
        groups[(window.series.freq, window.horizon)].append(i)

    predictions: list[np.ndarray | None] = [None] * len(windows)
    started = time.perf_counter()
    batch = int(cfg["batch_size"])
    for (freq, horizon), indices in groups.items():
        for at in range(0, len(indices), batch):
            chunk = indices[at : at + batch]
            request = ForecastRequest(
                contexts=[windows[i].history(length) for i in chunk],
                horizon=horizon,
                freq=freq,
                season=season_of(freq, cfg),
                quantiles=quantiles,
            )
            result = np.asarray(forecaster.predict(request), dtype=np.float64)
            expected = (len(chunk), len(quantiles), horizon)
            if result.shape != expected:
                raise ValueError(f"예측 모양이 다름: {result.shape} != {expected}")
            for i, row in zip(chunk, result, strict=True):
                predictions[i] = row
    seconds = time.perf_counter() - started

    # 예측 길이가 구간마다 다를 수 있어, 가장 긴 길이에 맞춰 NaN으로 채워 저장한다.
    width = max(w.horizon for w in windows)
    stacked = np.full((len(windows), len(quantiles), width), np.nan)
    for i, row in enumerate(predictions):
        stacked[i, :, : row.shape[1]] = row
    return {
        "keys": np.array([w.key for w in windows]),
        "quantiles": quantiles,
        "pred": stacked,
        "seconds": seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument(
        "--limit", type=int, help="시험용: 데이터셋마다 앞의 N개 구간만"
    )
    parser.add_argument("--seed", type=int, help="표본을 뽑는 모델의 난수 시드")
    args = parser.parse_args()

    cfg = load_yaml("experiment.yaml")
    forecaster = build_forecaster(args.model, args.seed)
    tsfm = forecaster.kind == "tsfm"
    label = args.model if args.seed is None else f"{args.model}@seed{args.seed}"
    out_dir = PREDICTION_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets or dataset_names():
        result = forecast_dataset(forecaster, dataset, cfg, args.limit)
        count = len(result["keys"])
        if not np.isfinite(result["pred"][~np.isnan(result["pred"])]).all():
            raise ValueError(f"{dataset}: 유한하지 않은 예측값")
        if args.limit:
            print(
                f"[시험] {args.model} {dataset}: {count}개, {result['seconds']:.1f}초"
            )
            continue
        np.savez_compressed(out_dir / f"{dataset}.npz", **result)
        info = {
            "model": label,
            "weights": forecaster.weights,
            # 가중치가 나중에 갱신돼도 어느 것으로 낸 결과인지 알 수 있게 남긴다.
            "revision": cached_revision(forecaster.weights) if tsfm else "",
            "parameters": count_parameters(forecaster) if tsfm else 0,
            "probabilistic": forecaster.probabilistic,
            "kind": forecaster.kind,
            "dataset": dataset,
            "windows": count,
            "seconds": round(result["seconds"], 2),
            "seed": cfg["seed"],
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "versions": _versions(),
        }
        (out_dir / f"{dataset}.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"{args.model} {dataset}: {count}개 구간, {result['seconds']:.1f}초")


if __name__ == "__main__":
    main()
