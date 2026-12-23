"""저장된 예측값으로 지표를 계산하고 결과 표를 만든다.

모델을 불러오지 않는다. `outputs/predictions/`에 있는 모델만 평가한다.

실행: uv run python -m tsfm_lab.experiments.evaluate
"""

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from tsfm_lab.common.data import dataset_names, load_yaml, season_of
from tsfm_lab.common.metrics import (
    geometric_mean,
    mase,
    quantile_loss_sum,
    seasonal_error,
    weighted_quantile_loss,
)
from tsfm_lab.common.paths import METRIC_DIR, PREDICTION_DIR, REPORT_DIR
from tsfm_lab.experiments.run_forecast import collect_windows

# 상대 점수가 이 값 이상이면 표에 숫자 대신 `발산`이라고 적는다.
DIVERGED = 1000


def evaluate_dataset(model: str, dataset: str, cfg: dict) -> list[dict]:
    """과제(task)마다 MASE와 WQL을 계산한다."""
    saved = np.load(PREDICTION_DIR / model / f"{dataset}.npz")
    info = json.loads(
        (PREDICTION_DIR / model / f"{dataset}.json").read_text(encoding="utf-8")
    )
    windows = collect_windows(dataset, cfg)
    if [w.key for w in windows] != saved["keys"].tolist():
        raise ValueError(f"{model} {dataset}: 저장된 예측값과 평가 구간이 다름")

    quantiles = saved["quantiles"]
    median = int(np.argmin(np.abs(quantiles - 0.5)))
    mases: dict[str, list[float]] = defaultdict(list)
    losses: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(quantiles)))
    weights: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)

    for window, pred in zip(windows, saved["pred"], strict=True):
        pred = pred[:, : window.horizon]
        target = window.target
        task = window.series.task
        counts[task] += 1
        # 분모는 예측 시작 전의 전체 과거로 구한다. 모델의 입력 길이와 무관하게 같다.
        scale = seasonal_error(
            window.series.values[: window.start], season_of(window.series.freq, cfg)
        )
        mases[task].append(mase(target, pred[median], scale))
        losses[task] += quantile_loss_sum(target, pred, quantiles)
        weights[task] += float(np.nansum(np.abs(target)))

    rows = []
    for task in counts:
        valid = [m for m in mases[task] if np.isfinite(m)]
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "task": task,
                "windows": counts[task],
                "mase_windows": len(valid),
                "mase": float(np.mean(valid)) if valid else float("nan"),
                "wql": weighted_quantile_loss(losses[task], weights[task])
                if info["probabilistic"]
                else float("nan"),
            }
        )
    return rows


def run_info(models: list[str]) -> pd.DataFrame:
    rows = []
    for model in models:
        seconds, windows, weights, kind, prob = 0.0, 0, "", "", True
        for path in sorted((PREDICTION_DIR / model).glob("*.json")):
            info = json.loads(path.read_text(encoding="utf-8"))
            seconds += info["seconds"]
            windows += info["windows"]
            weights, kind, prob = info["weights"], info["kind"], info["probabilistic"]
        rows.append(
            {
                "model": model,
                "kind": kind,
                "weights": weights,
                "probabilistic": prob,
                "windows": windows,
                "seconds": round(seconds, 1),
                "ms_per_window": round(1000 * seconds / max(windows, 1), 1),
            }
        )
    return pd.DataFrame(rows)


def relative_scores(tasks: pd.DataFrame, reference: str) -> pd.DataFrame:
    """과제별 점수를 기준 방법의 점수로 나누고, 데이터셋 안에서 기하평균한다."""
    ref = tasks[tasks["model"] == reference].set_index("task")
    rows = []
    for (model, dataset), group in tasks.groupby(["model", "dataset"], sort=False):
        rel_mase = (group["mase"].to_numpy() / ref.loc[group["task"], "mase"]).tolist()
        rel_wql = (group["wql"].to_numpy() / ref.loc[group["task"], "wql"]).tolist()
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "tasks": len(group),
                "mase": float(np.nanmean(group["mase"])),
                "rel_mase": geometric_mean(rel_mase),
                "rel_wql": geometric_mean(rel_wql),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_yaml("experiment.yaml")
    datasets = dataset_names()
    order = [*cfg["baselines"], *cfg["models"]]
    models = [
        m
        for m in order
        if all((PREDICTION_DIR / m / f"{d}.npz").exists() for d in datasets)
    ]
    skipped = [m for m in order if m not in models]

    tasks = pd.DataFrame(
        [row for m in models for d in datasets for row in evaluate_dataset(m, d, cfg)]
    )
    per_dataset = relative_scores(tasks, cfg["reference"])
    overall = (
        per_dataset.groupby("model", sort=False)
        .agg(
            rel_mase=("rel_mase", lambda s: geometric_mean(s.tolist())),
            rel_wql=("rel_wql", lambda s: geometric_mean(s.tolist())),
        )
        .reset_index()
        .merge(run_info(models), on="model")
    )

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tasks.to_csv(METRIC_DIR / "tasks.csv", index=False, float_format="%.6g")
    per_dataset.to_csv(METRIC_DIR / "datasets.csv", index=False, float_format="%.6g")
    overall.to_csv(METRIC_DIR / "overall.csv", index=False, float_format="%.6g")

    def show(value: float) -> str:
        """빈 값은 비우고, 예측 구간이 발산한 값은 숫자 대신 글자로 적는다."""
        if not np.isfinite(value):
            return ""
        if value >= DIVERGED:
            return "발산"
        return f"{value:.3f}"

    def pivot(column: str) -> pd.DataFrame:
        table = per_dataset.pivot(index="model", columns="dataset", values=column)
        table = table.loc[models, datasets]
        table.insert(0, "전체", overall.set_index("model").loc[models, column])
        return table.map(show)

    report = [
        "# 비교 결과",
        "",
        "`uv run python -m tsfm_lab.experiments.evaluate`가 만든 파일이다. 직접 고치지 않는다.",
        "",
        f"기준 방법은 `{cfg['reference']}`이고, 값은 기준 방법 대비 상대 점수다. "
        "1보다 작으면 기준보다 정확하다. 전체는 데이터셋별 값의 기하평균이다.",
        "",
        "## 상대 MASE (점 예측)",
        "",
        pivot("rel_mase").to_markdown(),
        "",
        "## 상대 WQL (확률 예측)",
        "",
        "점 예측만 내는 모델은 비워 둔다. "
        f"`발산`은 상대 점수가 {DIVERGED} 이상인 칸이다. "
        "분위수 예측값이 실제 값의 범위를 크게 벗어난 경우이며, "
        "정확한 값은 `outputs/metrics/datasets.csv`에 있다.",
        "",
        pivot("rel_wql").to_markdown(),
        "",
        "## 실행 정보",
        "",
        overall[
            ["model", "kind", "weights", "windows", "seconds", "ms_per_window"]
        ].to_markdown(index=False),
        "",
        "`seconds`는 예측 함수 호출에 걸린 시간의 합이다. "
        "여러 방법을 같은 컴퓨터에서 동시에 실행한 경우가 있어 방법 간 속도 비교에는 쓰지 않는다.",
        "",
    ]
    excluded = cfg.get("sensitivity_exclude", [])
    if excluded:
        # 일부 모델의 사전학습 데이터와 성격이 같은 데이터셋을 빼고 전체 점수를 다시 구한다.
        kept = per_dataset[~per_dataset["dataset"].isin(excluded)]
        partial = (
            kept.groupby("model", sort=False)
            .agg(
                rel_mase=("rel_mase", lambda s: geometric_mean(s.tolist())),
                rel_wql=("rel_wql", lambda s: geometric_mean(s.tolist())),
            )
            .loc[models]
        )
        partial.to_csv(METRIC_DIR / "overall_excluded.csv", float_format="%.6g")
        report += [
            f"## {', '.join(excluded)}을 뺀 전체 점수",
            "",
            "`configs/experiment.yaml`의 `sensitivity_exclude`에 적은 데이터셋을 빼고 "
            "나머지 데이터셋의 기하평균을 구한 값이다.",
            "",
            partial.map(show).to_markdown(),
            "",
        ]
    if skipped:
        report += ["예측값이 없어 뺀 방법: " + ", ".join(skipped), ""]
    (REPORT_DIR / "results.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
