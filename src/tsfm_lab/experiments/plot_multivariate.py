"""다변량 입력의 짝 비교를 그린다. `evaluate_multivariate`가 만든 지표 파일만 읽는다.

실행: uv run python -m tsfm_lab.experiments.plot_multivariate
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

from tsfm_lab.common.data import dataset_names, load_yaml  # noqa: E402
from tsfm_lab.common.paths import FIGURE_DIR, METRIC_DIR  # noqa: E402
from tsfm_lab.experiments.plot_results import (  # noqa: E402
    GRID,
    NAMES,
    TEXT,
    TEXT_SECONDARY,
    setup,
)

# 넣은 변수의 종류마다 색과 표식 하나. 대조는 회색으로 둔다.
SERIES = {
    "같은 묶음의 변수": ("#257de0", "o"),
    "다른 묶음의 변수": ("#8a8a8a", "s"),
    "순서를 섞은 변수": ("#f47230", "^"),
}
BASE = "대상 변수만"
# 축의 범위는 모델마다 다르게 잡는다. 두 모델의 변화 폭이 열 배쯤 달라서다.
TICKS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0]


def limits(part: pd.DataFrame) -> tuple[float, float, list[float]]:
    """95% 범위가 모두 들어가는 축의 범위와 눈금."""
    low = min(part["mase_low"].min(), part["wql_low"].min()) / 1.03
    high = max(part["mase_high"].max(), part["wql_high"].max()) * 1.03
    ticks = [t for t in TICKS if low <= t <= high]
    if high / low > 1.6:
        # 범위가 넓으면 촘촘한 눈금이 겹친다.
        ticks = [t for t in ticks if t not in (0.95, 1.05, 1.1)]
    return low, high, ticks


def main() -> None:
    setup()
    cfg = load_yaml("experiment.yaml")
    pairs = pd.read_csv(METRIC_DIR / "multivariate_pairs.csv")
    pairs = pairs[pairs["base_input"] == BASE]
    methods = [m for m in cfg["multivariate"]["models"] if m in set(pairs["method"])]
    rows = ["전체", *dataset_names()]
    metrics = [("mase", "MASE의 비 (점 예측)"), ("wql", "WQL의 비 (확률 예측)")]
    fig, axes = plt.subplots(
        len(metrics),
        len(methods),
        figsize=(6.4 * len(methods), 5.0 * len(metrics)),
        sharex="col",
        sharey=True,
        squeeze=False,
    )
    for r, (metric, label) in enumerate(metrics):
        for c, method in enumerate(methods):
            ax = axes[r][c]
            shown = pairs[(pairs["method"] == method) & pairs["group"].isin(rows)]
            low, high, ticks = limits(shown[shown["input"].isin(SERIES)])
            ax.axvline(1.0, color=TEXT_SECONDARY, linewidth=1)
            for at, (kind, (color, marker)) in enumerate(SERIES.items()):
                part = pairs[(pairs["method"] == method) & (pairs["input"] == kind)]
                part = part.set_index("group").reindex(rows).dropna(how="all")
                if part.empty:
                    continue
                # 두 종류가 겹치지 않게 위아래로 조금 벌린다.
                y = [rows.index(g) + (at - 1) * 0.26 for g in part.index]
                x = part[f"{metric}_ratio"]
                ax.errorbar(
                    x,
                    y,
                    xerr=[x - part[f"{metric}_low"], part[f"{metric}_high"] - x],
                    fmt=marker,
                    color=color,
                    markersize=6.5,
                    markeredgecolor="#ffffff",
                    markeredgewidth=1.5,
                    elinewidth=2,
                    capsize=0,
                )
            ax.axhline(0.5, color=GRID, linewidth=1.2)
            ax.set_xscale("log")
            ax.set_xlim(low, high)
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels([f"{t:g}" for t in ticks])
            ax.set_yticks(range(len(rows)), rows)
            ax.set_ylim(len(rows) - 0.5, -0.6)
            ax.set_title(f"{NAMES[method]}: {label}", loc="left", fontsize=11.5, pad=10)
            ax.xaxis.grid(True, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            for side in ("top", "right", "left", "bottom"):
                ax.spines[side].set_visible(False)
            if r == len(metrics) - 1:
                ax.set_xlabel(
                    "대상 변수만 넣었을 때와의 점수 비 (1보다 작으면 더 정확, 로그 축)"
                )
    handles = [
        Line2D(
            [], [], color=color, marker=marker, linewidth=2, label=kind + "를 함께 넣음"
        )
        for kind, (color, marker) in SERIES.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.955),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.suptitle(
        "다변량 입력의 효과: 점은 점수의 비, 선은 95% 범위 (가로축 범위는 모델마다 다름)",
        x=0.01,
        y=0.99,
        ha="left",
        fontsize=13,
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "multivariate_ratios.png", dpi=130)
    plt.close(fig)
    print(FIGURE_DIR / "multivariate_ratios.png")


if __name__ == "__main__":
    main()
