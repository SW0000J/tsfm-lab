"""지표 파일로 결과 그림을 만든다. 예측값이나 모델은 필요 없다.

`outputs/metrics/`의 CSV만 읽으므로 `evaluate`를 실행한 뒤라면 어느 환경에서든 돈다.

실행: uv run python -m tsfm_lab.experiments.plot_results
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from tsfm_lab.common.paths import FIGURE_DIR, METRIC_DIR  # noqa: E402
from tsfm_lab.experiments.evaluate import DIVERGED  # noqa: E402

NAMES = {
    "seasonal_naive": "Seasonal Naive",
    "naive": "Naive",
    "auto_ets": "AutoETS",
    "auto_theta": "AutoTheta",
    "auto_arima": "AutoARIMA",
    "chronos": "Chronos-Bolt (small)",
    "chronos-tiny": "Chronos-Bolt (tiny)",
    "chronos-mini": "Chronos-Bolt (mini)",
    "chronos-base": "Chronos-Bolt (base)",
    "timesfm": "TimesFM 2.5 (200M)",
    "moirai": "Moirai 1.1-R (small)",
    "moirai-base": "Moirai 1.1-R (base)",
    "moirai-large": "Moirai 1.1-R (large)",
    "ttm": "TTM r2",
    "toto": "Toto 1.0 (151M)",
    "chronos3": "Chronos-3 (small)",
    "chronos3-tiny": "Chronos-3 (tiny)",
    "chronos3-mini": "Chronos-3 (mini)",
    "chronos3-base": "Chronos-3 (base)",
    "chronos3-large": "Chronos-3 (large)",
    "toto2": "Toto 2.0 (22M)",
    "toto2-4m": "Toto 2.0 (4M)",
    "toto2-313m": "Toto 2.0 (313M)",
    "toto2-1b": "Toto 2.0 (1B)",
}
KIND_LABEL = {"tsfm": "TSFM", "baseline": "베이스라인"}
# 종류(TSFM/베이스라인)만 색으로 구분한다. 방법의 이름은 축 라벨이 알려 준다.
KIND_COLOR = {"tsfm": "#257de0", "baseline": "#8a8a8a"}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e4e4e4"
# 1(Seasonal Naive와 같음)을 회색으로 두고, 더 정확하면 파랑, 덜 정확하면 빨강.
DIVERGING = LinearSegmentedColormap.from_list(
    "better_worse", ["#1b64be", "#84b9f3", "#efefef", "#f2a3a3", "#dc3c3d"]
)
# 한글 글꼴. 운영체제마다 있는 것을 순서대로 찾는다.
FONTS = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]


def setup() -> None:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [
        *[font for font in FONTS if font in installed],
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["text.color"] = TEXT
    plt.rcParams["axes.labelcolor"] = TEXT_SECONDARY
    plt.rcParams["xtick.color"] = TEXT_SECONDARY
    plt.rcParams["ytick.color"] = TEXT


def plot_overall(overall: pd.DataFrame) -> None:
    """전체 상대 점수를 방법별 막대로 그린다. 낮을수록 정확하다."""
    panels = [
        ("rel_mase", "상대 MASE (점 예측)"),
        ("rel_wql", "상대 WQL (확률 예측)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (column, title) in zip(axes, panels, strict=True):
        # 그릴 수 없는 값(없음, 발산)은 아래쪽에 모아 글자로 적는다.
        drawable = overall[column].notna() & (overall[column] < DIVERGED)
        table = pd.concat(
            [overall[drawable].sort_values(column), overall[~drawable]]
        ).reset_index(drop=True)
        limit = max(1.15, float(table.loc[: drawable.sum() - 1, column].max()) * 1.15)
        for row, item in table.iterrows():
            value = item[column]
            if pd.isna(value):
                ax.text(0.01, row, "점 예측만 냄", va="center", color=TEXT_SECONDARY)
            elif value >= DIVERGED:
                ax.text(0.01, row, "발산", va="center", color=TEXT_SECONDARY)
            else:
                ax.barh(row, value, height=0.58, color=KIND_COLOR[item["kind"]])
                ax.text(value + limit * 0.012, row, f"{value:.3f}", va="center")
        ax.axvline(1.0, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(
            1.0,
            -0.85,
            "Seasonal Naive = 1",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=TEXT_SECONDARY,
        )
        ax.set_yticks(range(len(table)), [NAMES[m] for m in table["model"]])
        ax.set_ylim(len(table) - 0.4, -0.95)
        ax.set_xlim(0, limit)
        ax.set_title(title, loc="left", fontsize=12, pad=14)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    fig.legend(
        handles=[Patch(color=KIND_COLOR[k], label=KIND_LABEL[k]) for k in KIND_COLOR],
        loc="upper right",
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        "Seasonal Naive 대비 상대 점수: 일곱 데이터셋의 기하평균, 낮을수록 정확",
        x=0.01,
        ha="left",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURE_DIR / "overall_scores.png", dpi=130)
    plt.close(fig)
    print(FIGURE_DIR / "overall_scores.png")


def plot_datasets(per_dataset: pd.DataFrame, overall: pd.DataFrame) -> None:
    """데이터셋별 상대 점수를 방법 × 데이터셋 표로 그린다."""
    models = overall["model"].tolist()
    datasets = per_dataset["dataset"].drop_duplicates().tolist()
    panels = [
        ("rel_mase", "상대 MASE (점 예측)"),
        ("rel_wql", "상대 WQL (확률 예측)"),
    ]
    # 색의 범위는 절반(0.5)에서 두 배(2)까지로 고정한다. 범위 밖의 값은 끝 색으로 칠한다.
    norm = LogNorm(vmin=0.5, vmax=2.0)
    fig, axes = plt.subplots(2, 1, figsize=(12, 9.4))
    for ax, (column, title) in zip(axes, panels, strict=True):
        table = per_dataset.pivot(index="model", columns="dataset", values=column)
        table = table.loc[models, datasets]
        table.insert(0, "전체", overall.set_index("model").loc[models, column])
        values = table.to_numpy(dtype=float)
        shown = np.where(np.isfinite(values), np.clip(values, 0.5, 2.0), np.nan)
        cmap = DIVERGING.copy()
        cmap.set_bad("#ffffff")
        image = ax.imshow(shown, cmap=cmap, norm=norm, aspect="auto")
        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                value = values[row, col]
                if not np.isfinite(value):
                    label, color = "없음", TEXT_SECONDARY
                elif value >= DIVERGED:
                    label, color = "발산", "#ffffff"
                else:
                    label = f"{value:.2f}"
                    # 진한 칸에서는 흰 글자가 읽힌다.
                    dark = value <= 0.62 or value >= 1.6
                    color = "#ffffff" if dark else TEXT
                ax.text(col, row, label, ha="center", va="center", color=color)
        ax.set_xticks(range(len(table.columns)), table.columns, fontsize=9)
        ax.set_yticks(range(len(models)), [NAMES[m] for m in models])
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        # 칸 사이에 흰 간격을 둔다.
        ax.set_xticks(np.arange(-0.5, len(table.columns)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(models)), minor=True)
        ax.grid(which="minor", color="#ffffff", linewidth=2)
        ax.tick_params(which="minor", length=0)
        # '전체' 열과 TSFM 행을 나머지와 구분한다.
        ax.axvline(0.5, color=TEXT, linewidth=1.2)
        first_tsfm = overall["kind"].tolist().index("tsfm")
        ax.axhline(first_tsfm - 0.5, color=TEXT, linewidth=1.2)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, loc="left", fontsize=12, pad=26)
        bar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.015)
        bar.set_ticks(
            [0.5, 0.71, 1.0, 1.41, 2.0], labels=["≤0.5", "0.71", "1", "1.41", "≥2"]
        )
        bar.ax.minorticks_off()
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=8.5)
    fig.suptitle(
        "데이터셋별 상대 점수: 1보다 작으면(파랑) Seasonal Naive보다 정확, "
        "크면(빨강) 덜 정확",
        x=0.01,
        ha="left",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIGURE_DIR / "dataset_scores.png", dpi=130)
    plt.close(fig)
    print(FIGURE_DIR / "dataset_scores.png")


def main() -> None:
    setup()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    overall = pd.read_csv(METRIC_DIR / "overall.csv")
    per_dataset = pd.read_csv(METRIC_DIR / "datasets.csv")
    plot_overall(overall)
    plot_datasets(per_dataset, overall)


if __name__ == "__main__":
    main()
