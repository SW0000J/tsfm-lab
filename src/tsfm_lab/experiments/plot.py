"""데이터셋마다 평가 구간 하나를 골라 방법별 예측을 그린다.

실행: uv run python -m tsfm_lab.experiments.plot
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tsfm_lab.common.data import dataset_names, load_yaml  # noqa: E402
from tsfm_lab.common.paths import FIGURE_DIR, PREDICTION_DIR  # noqa: E402
from tsfm_lab.experiments.run_forecast import collect_windows  # noqa: E402

SHOWN = [
    "seasonal_naive",
    "chronos",
    "timesfm",
    "moirai",
    "ttm",
    "toto",
    "toto2",
    "chronos3",
]
HISTORY = 288


def main() -> None:
    cfg = load_yaml("experiment.yaml")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    datasets = dataset_names()
    fig, axes = plt.subplots(len(datasets), 1, figsize=(11, 2.6 * len(datasets)))
    for ax, dataset in zip(axes, datasets, strict=True):
        windows = collect_windows(dataset, cfg)
        # 가운데 구간 하나를 쓴다. 모든 방법이 같은 구간을 예측했다.
        at = len(windows) // 2
        window = windows[at]
        past = window.history(HISTORY)
        x_past = np.arange(-len(past), 0)
        x_future = np.arange(window.horizon)
        ax.plot(x_past, past, color="0.45", linewidth=1)
        ax.plot(x_future, window.target, color="black", linewidth=1.4, label="actual")
        for model in SHOWN:
            path = PREDICTION_DIR / model / f"{dataset}.npz"
            if not path.exists():
                continue
            saved = np.load(path)
            median = int(np.argmin(np.abs(saved["quantiles"] - 0.5)))
            pred = saved["pred"][at, median, : window.horizon]
            ax.plot(x_future, pred, linewidth=1.1, label=model)
        ax.axvline(0, color="0.7", linewidth=0.8)
        ax.set_title(f"{dataset} | {window.series.series_id} | {window.series.freq}")
        ax.legend(loc="upper left", fontsize=7, ncol=6)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "forecast_examples.png", dpi=110)
    print(FIGURE_DIR / "forecast_examples.png")


if __name__ == "__main__":
    main()
