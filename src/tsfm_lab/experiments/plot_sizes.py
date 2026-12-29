"""가중치의 크기와 점수의 관계를 그린다.

`evaluate`와 `evaluate_sizes`가 만든 지표 파일과 `describe_weights`가 적은 파라미터 수를
읽는다. 예측값이나 모델은 필요 없다.

실행: uv run python -m tsfm_lab.experiments.plot_sizes
"""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

from tsfm_lab.common.data import load_yaml  # noqa: E402
from tsfm_lab.common.paths import FIGURE_DIR, METRIC_DIR  # noqa: E402
from tsfm_lab.experiments.plot_results import (  # noqa: E402
    GRID,
    TEXT,
    TEXT_SECONDARY,
    setup,
)

# 크기를 바꿔 본 계열만 색으로 구분한다. 크기가 하나뿐인 모델은 회색 점으로 둔다.
FAMILY = {
    "chronos": ("Chronos-Bolt", "#257de0"),
    "moirai": ("Moirai 1.1-R", "#f47230"),
    "toto2": ("Toto 2.0", "#00b894"),
    "chronos3": ("Chronos-3", "#7d5fd0"),
}
OTHER = "#8a8a8a"
# 이름과, 점을 기준으로 이름표를 둘 자리(가로 맞춤, 점에서 떨어진 거리).
# Toto와 TimesFM은 파라미터 수가 가까워 이름표를 좌우로 갈라 둔다.
SINGLE = {
    "timesfm": ("TimesFM 2.5", "left", (9, -4)),
    "toto": ("Toto 1.0", "right", (-9, -4)),
    "ttm": ("TTM r2", "center", (0, -16)),
}
TICKS = {1e6: "100만", 1e7: "1,000만", 1e8: "1억", 1e9: "10억"}


# 크기를 적지 않은 이름이 뜻하는 기본 크기. 여기에 없는 계열은 small이다.
DEFAULT_SIZE = {"toto2": "22m"}
# 크기 이름표를 점 아래에 두는 계열. Toto 2.0과 Chronos-3는 선이 가까워 위아래로 갈라 둔다.
BELOW = {"chronos3"}


def size_label(model: str) -> str:
    """점 옆에 적는 크기 이름. 크기를 적지 않은 이름은 그 계열의 기본 크기다."""
    family, _, size = model.partition("-")
    return size or DEFAULT_SIZE.get(family, "small")


def main() -> None:
    setup()
    cfg = load_yaml("experiment.yaml")
    sizes = pd.read_csv(METRIC_DIR / "sizes.csv")
    overall = pd.read_csv(METRIC_DIR / "overall.csv").set_index("model")
    singles = []
    for model, (name, align, offset) in SINGLE.items():
        path = METRIC_DIR / "weights" / f"{model}.json"
        if model in overall.index and path.exists():
            info = json.loads(path.read_text(encoding="utf-8"))
            singles.append(
                (name, align, offset, info["parameters"], overall.loc[model])
            )

    panels = [("rel_mase", "상대 MASE (점 예측)"), ("rel_wql", "상대 WQL (확률 예측)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, (column, title) in zip(axes, panels, strict=True):
        for family, members in cfg["size_variants"].items():
            name, color = FAMILY[family]
            rows = sizes.set_index("model").reindex(members).dropna(subset=[column])
            ax.plot(
                rows["parameters"],
                rows[column],
                color=color,
                linewidth=2,
                marker="o",
                markersize=8,
                markeredgecolor="#ffffff",
                markeredgewidth=2,
                zorder=3,
            )
            for model, row in rows.iterrows():
                ax.annotate(
                    size_label(model),
                    (row["parameters"], row[column]),
                    xytext=(0, -18) if family in BELOW else (0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9.5,
                    color=TEXT,
                )
        for name, align, offset, parameters, row in singles:
            if pd.isna(row[column]):
                continue
            ax.plot(
                parameters,
                row[column],
                color=OTHER,
                marker="o",
                markersize=8,
                markeredgecolor="#ffffff",
                markeredgewidth=2,
                linestyle="none",
                zorder=2,
            )
            ax.annotate(
                name,
                (parameters, row[column]),
                xytext=offset,
                textcoords="offset points",
                ha=align,
                fontsize=9.5,
                color=TEXT_SECONDARY,
            )
        ax.set_xscale("log")
        ax.set_xlim(4e5, 4e9)
        ax.xaxis.set_major_locator(FixedLocator(list(TICKS)))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([TICKS[t] for t in TICKS])
        ax.set_xlabel("파라미터 수 (로그 축)")
        ax.set_title(title, loc="left", fontsize=12, pad=12)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Seasonal Naive 대비 상대 점수 (낮을수록 정확)")
    handles = [
        Line2D([], [], color=color, marker="o", linewidth=2, label=name)
        for name, color in FAMILY.values()
    ]
    handles.append(
        Line2D(
            [],
            [],
            color=OTHER,
            marker="o",
            linestyle="none",
            label="크기가 하나인 모델",
        )
    )
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=10)
    fig.suptitle(
        "가중치의 크기와 점수: 같은 계열 안에서 크기만 바꾼 결과",
        x=0.01,
        ha="left",
        fontsize=13,
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "size_scores.png", dpi=130)
    plt.close(fig)
    print(FIGURE_DIR / "size_scores.png")


if __name__ == "__main__":
    main()
