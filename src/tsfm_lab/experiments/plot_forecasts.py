"""방법과 데이터셋의 조합마다 실제 값과 예측값을 그린 그림을 하나씩 만든다.

그림은 `outputs/figures/forecasts/<방법>/<데이터셋>.png`에 저장한다. 그림 하나에는
평가 구간 여섯 개가 들어가고, 칸마다 그 구간 하나의 MASE를 적는다.

같은 데이터셋이면 어느 방법의 그림이든 같은 구간을 같은 세로축으로 그린다.
두 방법의 그림을 나란히 놓으면 같은 자리의 칸끼리 바로 비교할 수 있다.

실행: uv run python -m tsfm_lab.experiments.plot_forecasts
      uv run python -m tsfm_lab.experiments.plot_forecasts --models toto timesfm
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from tsfm_lab.common.data import (  # noqa: E402
    Window,
    dataset_names,
    load_yaml,
    season_of,
)
from tsfm_lab.common.metrics import mase, seasonal_error  # noqa: E402
from tsfm_lab.common.paths import FIGURE_DIR, METRIC_DIR, PREDICTION_DIR  # noqa: E402
from tsfm_lab.experiments.evaluate import DIVERGED  # noqa: E402
from tsfm_lab.experiments.plot_results import (  # noqa: E402
    GRID,
    NAMES,
    TEXT,
    TEXT_SECONDARY,
    setup,
)
from tsfm_lab.experiments.run_forecast import collect_windows  # noqa: E402

# 그림 하나에 넣는 구간 수. 전체 구간을 같은 간격으로 나눠 고른다.
ROWS, COLUMNS = 2, 3
# 예측 구간 앞에 함께 그리는 과거의 길이(예측 길이의 배수).
HISTORY_FACTOR = 3
ACTUAL = "#191919"
HISTORY = "#8a8a8a"
FORECAST = "#257de0"
BAND = "#b6d5f8"


def pick(windows: list[Window], cfg: dict) -> list[int]:
    """구간 목록에서 같은 간격으로 위치를 고른다. 방법과 무관하게 같은 구간이 나온다.

    값이 전혀 변하지 않는 구간은 예측을 비교할 것이 없고 MASE도 계산되지 않아 뺀다.
    """
    usable = []
    for at, window in enumerate(windows):
        seen = np.concatenate(
            [window.history(HISTORY_FACTOR * window.horizon), window.target]
        )
        seen = seen[np.isfinite(seen)]
        scale = seasonal_error(
            window.series.values[: window.start], season_of(window.series.freq, cfg)
        )
        if len(seen) and seen.max() > seen.min() and np.isfinite(scale) and scale > 0:
            usable.append(at)
    panels = ROWS * COLUMNS
    return [
        usable[int(len(usable) * (2 * i + 1) / (2 * panels))] for i in range(panels)
    ]


def plot_one(
    method: str,
    dataset: str,
    windows: list[Window],
    chosen: list[int],
    cfg: dict,
    scores: pd.DataFrame,
) -> None:
    saved = np.load(PREDICTION_DIR / method / f"{dataset}.npz")
    info = json.loads(
        (PREDICTION_DIR / method / f"{dataset}.json").read_text(encoding="utf-8")
    )
    quantiles = saved["quantiles"]
    median = int(np.argmin(np.abs(quantiles - 0.5)))
    low = int(np.argmin(np.abs(quantiles - 0.1)))
    high = int(np.argmin(np.abs(quantiles - 0.9)))

    fig, axes = plt.subplots(ROWS, COLUMNS, figsize=(15, 6.4))
    for ax, at in zip(axes.ravel(), chosen, strict=True):
        window = windows[at]
        horizon = window.horizon
        past = window.history(HISTORY_FACTOR * horizon)
        x_past = np.arange(-len(past), 0)
        x_future = np.arange(horizon)
        pred = saved["pred"][at, :, :horizon]
        if info["probabilistic"]:
            ax.fill_between(x_future, pred[low], pred[high], color=BAND, linewidth=0)
        ax.plot(x_past, past, color=HISTORY, linewidth=1)
        ax.plot(x_future, window.target, color=ACTUAL, linewidth=1.4)
        ax.plot(x_future, pred[median], color=FORECAST, linewidth=1.6)
        ax.axvline(0, color=GRID, linewidth=1)
        # 평가와 같은 방식으로 이 구간 하나의 MASE를 구한다.
        scale = seasonal_error(
            window.series.values[: window.start], season_of(window.series.freq, cfg)
        )
        score = mase(window.target, pred[median], scale)
        ax.text(
            0.985,
            0.95,
            f"MASE {score:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            color=TEXT,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2},
        )
        # 세로축은 과거와 실제 값으로 정한다. 방법이 달라도 같은 구간이면 범위가 같고,
        # 예측이 크게 벗어나도 실제 값의 모양이 눌리지 않는다.
        seen = np.concatenate([past, window.target])
        seen = seen[np.isfinite(seen)]
        span = float(seen.max() - seen.min()) or 1.0
        ax.set_ylim(seen.min() - 0.35 * span, seen.max() + 0.35 * span)
        ax.set_title(
            f"{window.series.series_id} · {window.series.freq} · 구간 {window.index}",
            fontsize=9.5,
            color=TEXT_SECONDARY,
            loc="left",
        )
        ax.tick_params(length=0, labelsize=8.5)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("예측 시작 시점 기준 시점 수 (0부터 예측)", fontsize=9)

    handles = [
        Line2D([], [], color=HISTORY, linewidth=1, label="과거"),
        Line2D([], [], color=ACTUAL, linewidth=1.4, label="실제 값"),
        Line2D([], [], color=FORECAST, linewidth=1.6, label="예측 (중앙값)"),
    ]
    if info["probabilistic"]:
        handles.append(Patch(color=BAND, label="80% 구간 (0.1 ~ 0.9 분위수)"))
    fig.legend(handles=handles, loc="upper right", ncol=4, frameon=False, fontsize=9.5)

    # 제목에 이 방법이 이 데이터셋 전체에서 받은 점수를 적는다.
    row = scores[(scores["model"] == method) & (scores["dataset"] == dataset)]
    summary = ""
    if len(row):
        rel_mase, rel_wql = (
            float(row["rel_mase"].iloc[0]),
            float(row["rel_wql"].iloc[0]),
        )
        summary = f"   데이터셋 전체: 상대 MASE {rel_mase:.3f}"
        if np.isfinite(rel_wql):
            shown = "발산" if rel_wql >= DIVERGED else f"{rel_wql:.3f}"
            summary += f", 상대 WQL {shown}"
    fig.suptitle(
        f"{NAMES[method]} · {dataset}{summary}", x=0.01, ha="left", fontsize=12.5
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIGURE_DIR / "forecasts" / method
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{dataset}.png", dpi=100)
    plt.close(fig)


def main() -> None:
    cfg = load_yaml("experiment.yaml")
    order = [*cfg["baselines"], *cfg["models"]]
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=order)
    parser.add_argument("--datasets", nargs="*", default=dataset_names())
    args = parser.parse_args()

    setup()
    scores = pd.read_csv(METRIC_DIR / "datasets.csv")
    # 크기만 다른 가중치의 점수는 evaluate_sizes가 따로 적는다.
    sizes = METRIC_DIR / "sizes_datasets.csv"
    if sizes.exists():
        extra = pd.read_csv(sizes)
        extra = extra[~extra["model"].isin(scores["model"])]
        scores = pd.concat([scores, extra], ignore_index=True)
    made = 0
    for dataset in args.datasets:
        windows = collect_windows(dataset, cfg)
        chosen = pick(windows, cfg)
        for method in args.models:
            if not (PREDICTION_DIR / method / f"{dataset}.npz").exists():
                print(f"예측값 없음: {method} {dataset}")
                continue
            plot_one(method, dataset, windows, chosen, cfg, scores)
            made += 1
    print(f"{made}개 그림: {FIGURE_DIR / 'forecasts'}")


if __name__ == "__main__":
    main()
