"""두 방법을 같은 평가 구간끼리 비교하는 계산. 크기 비교와 입력 길이 비교가 함께 쓴다."""

import numpy as np
import pandas as pd

from tsfm_lab.common.data import season_of
from tsfm_lab.common.metrics import mase, quantile_loss_sum, seasonal_error
from tsfm_lab.common.paths import PREDICTION_DIR
from tsfm_lab.experiments.run_forecast import collect_windows


def available(model: str, datasets: list[str]) -> bool:
    return all((PREDICTION_DIR / model / f"{d}.npz").exists() for d in datasets)


def window_scores(model: str, dataset: str, cfg: dict) -> pd.DataFrame:
    """평가 구간마다의 MASE, 분위수 손실(분위수 평균), 정답 절댓값의 합."""
    saved = np.load(PREDICTION_DIR / model / f"{dataset}.npz")
    windows = collect_windows(dataset, cfg)
    if [w.key for w in windows] != saved["keys"].tolist():
        raise ValueError(f"{model} {dataset}: 저장된 예측값과 평가 구간이 다름")
    quantiles = saved["quantiles"]
    median = int(np.argmin(np.abs(quantiles - 0.5)))
    rows = []
    for window, pred in zip(windows, saved["pred"], strict=True):
        pred = pred[:, : window.horizon]
        scale = seasonal_error(
            window.series.values[: window.start], season_of(window.series.freq, cfg)
        )
        rows.append(
            {
                "dataset": dataset,
                "task": window.series.task,
                "freq": window.series.freq,
                "mase": mase(window.target, pred[median], scale),
                "loss": float(
                    np.mean(quantile_loss_sum(window.target, pred, quantiles))
                ),
                "weight": float(np.nansum(np.abs(window.target))),
            }
        )
    return pd.DataFrame(rows)


def log_ratio(
    a: pd.DataFrame, b: pd.DataFrame, picks: dict | None = None
) -> tuple[float, float]:
    """전체 점수의 비 a / b의 로그. (MASE, WQL) 순서.

    전체 점수는 과제별 점수를 기준 방법으로 나눠 데이터셋 안에서, 다시 데이터셋 간에
    기하평균한 값이다. 두 방법의 비에서는 기준 방법이 약분되므로 과제별 점수의 비만
    기하평균하면 된다. picks는 과제마다 다시 뽑은 구간의 위치다.
    """
    per_dataset: dict[str, tuple[list[float], list[float]]] = {}
    for (dataset, task), index in a.groupby(
        ["dataset", "task"], sort=False
    ).groups.items():
        rows = np.asarray(index)
        if picks is not None:
            rows = rows[picks[(dataset, task)]]
        ma, mb = a["mase"].to_numpy()[rows], b["mase"].to_numpy()[rows]
        # 과제의 MASE는 계산되는 구간만의 평균이다. evaluate와 같다.
        with np.errstate(invalid="ignore", divide="ignore"):
            mase_ratio = (
                np.log(np.nanmean(ma) / np.nanmean(mb))
                if np.isfinite(ma).any()
                else np.nan
            )
            wa = a["loss"].to_numpy()[rows].sum()
            wb = b["loss"].to_numpy()[rows].sum()
            # 정답이 전부 0인 과제는 WQL을 계산하지 않는다. evaluate와 같다.
            weight = a["weight"].to_numpy()[rows].sum()
            wql_ratio = np.log(wa / wb) if min(wa, wb, weight) > 0 else np.nan
        slot = per_dataset.setdefault(dataset, ([], []))
        slot[0].append(mase_ratio)
        slot[1].append(wql_ratio)

    def combine(position: int) -> float:
        means = []
        for values in per_dataset.values():
            finite = [v for v in values[position] if np.isfinite(v)]
            if finite:
                means.append(float(np.mean(finite)))
        return float(np.mean(means)) if means else float("nan")

    return combine(0), combine(1)


def compare(
    a: pd.DataFrame, b: pd.DataFrame, samples: int, rng: np.random.Generator
) -> dict:
    """방법 a를 b와 같은 구간끼리 비교한다. 비가 1보다 작으면 a가 더 정확하다."""
    point = log_ratio(a, b)
    groups = a.groupby(["dataset", "task"], sort=False).groups
    draws = np.empty((samples, 2))
    for at in range(samples):
        # 과제 안에서 평가 구간을 같은 개수만큼 복원 추출한다. 두 방법에 같은 구간을 쓴다.
        picks = {
            key: rng.integers(0, len(index), len(index))
            for key, index in groups.items()
        }
        draws[at] = log_ratio(a, b, picks)
    low, high = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    valid = np.isfinite(a["mase"]) & np.isfinite(b["mase"])
    better = (a["mase"] < b["mase"])[valid]
    tied = (a["mase"] == b["mase"])[valid]
    return {
        "mase_ratio": float(np.exp(point[0])),
        "mase_low": float(np.exp(low[0])),
        "mase_high": float(np.exp(high[0])),
        "wql_ratio": float(np.exp(point[1])),
        "wql_low": float(np.exp(low[1])),
        "wql_high": float(np.exp(high[1])),
        "windows": int(valid.sum()),
        "win_rate": float(better.mean()),
        "tie_rate": float(tied.mean()),
    }
