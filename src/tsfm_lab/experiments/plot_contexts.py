"""입력 길이와 점수의 관계를 그린다. `evaluate_contexts`가 만든 지표 파일만 읽는다.

실행: uv run python -m tsfm_lab.experiments.plot_contexts
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

from tsfm_lab.common.data import load_yaml  # noqa: E402
from tsfm_lab.common.paths import FIGURE_DIR, METRIC_DIR  # noqa: E402
from tsfm_lab.experiments.plot_results import GRID, NAMES, TEXT, setup  # noqa: E402

# 방법마다 색 하나. 순서를 고정해, 방법이 빠져도 남은 방법의 색이 바뀌지 않게 한다.
COLORS = {
    "toto": "#257de0",
    "toto2": "#7d5fd0",
    "chronos3": "#191919",
    "timesfm": "#f47230",
    "chronos": "#00b894",
    "moirai": "#f2a600",
    "ttm": "#ee7fac",
    "auto_theta": "#8a8a8a",
}
SHORT = {
    "toto": "Toto 1.0",
    "toto2": "Toto 2.0",
    "chronos3": "Chronos-3",
    "timesfm": "TimesFM",
    "chronos": "Chronos-Bolt",
    "moirai": "Moirai",
    "ttm": "TTM",
    "auto_theta": "AutoTheta",
}
# 선의 끝이 가까운 두 이름이 겹치지 않게 위아래로 조금 옮긴다.
NUDGE = {
    ("rel_wql", "auto_theta"): 6,
    ("rel_wql", "chronos"): -7,
    # TimesFM 2.5, Toto 2.0, Chronos-3는 끝점이 가까워 이름표를 위아래로 갈라 둔다.
    ("rel_mase", "timesfm"): 9,
    ("rel_mase", "toto2"): -2,
    ("rel_mase", "chronos3"): -12,
    ("rel_wql", "timesfm"): 1,
    ("rel_wql", "toto2"): 12,
    ("rel_wql", "chronos3"): -10,
}
TICKS = [512, 1024, 2048, 4096]


def main() -> None:
    setup()
    cfg = load_yaml("experiment.yaml")
    table = pd.read_csv(METRIC_DIR / "contexts.csv")
    methods = [m for m in COLORS if m in cfg["context_variants"]]
    panels = [("rel_mase", "상대 MASE (점 예측)"), ("rel_wql", "상대 WQL (확률 예측)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, (column, title) in zip(axes, panels, strict=True):
        for method in methods:
            rows = table[table["method"] == method].sort_values("context")
            rows = rows.dropna(subset=[column])
            if rows.empty:
                continue
            ax.plot(
                rows["context"],
                rows[column],
                color=COLORS[method],
                linewidth=2,
                # 통계 베이스라인은 점선으로 구분한다.
                linestyle="--" if method == "auto_theta" else "-",
                marker="o",
                markersize=8,
                markeredgecolor="#ffffff",
                markeredgewidth=2,
            )
            # 색만으로 방법을 가리지 않도록 선의 끝에 이름을 적는다.
            ax.annotate(
                SHORT[method],
                (rows["context"].iloc[-1], rows[column].iloc[-1]),
                xytext=(9, NUDGE.get((column, method), 0)),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=TEXT,
            )
        ax.set_xscale("log", base=2)
        ax.set_xlim(430, 7200)
        ax.xaxis.set_major_locator(FixedLocator(TICKS))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t:,}" for t in TICKS])
        ax.set_xlabel("모델에 넣은 과거 값의 개수 (로그 축)")
        ax.set_title(title, loc="left", fontsize=12, pad=12)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Seasonal Naive 대비 상대 점수 (낮을수록 정확)")
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[m],
            marker="o",
            linewidth=2,
            linestyle="--" if m == "auto_theta" else "-",
            label=NAMES[m],
        )
        for m in methods
    ]
    fig.legend(handles=handles, loc="upper right", ncol=6, frameon=False, fontsize=9.5)
    fig.suptitle(
        "입력 길이와 점수: 입력 길이만 바꾼 결과",
        x=0.01,
        y=0.99,
        ha="left",
        fontsize=13,
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "context_scores.png", dpi=130)
    plt.close(fig)
    print(FIGURE_DIR / "context_scores.png")


if __name__ == "__main__":
    main()
