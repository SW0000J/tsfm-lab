"""입력 길이만 바꾼 실행을 규약의 입력 길이로 낸 결과와 비교한다.

`configs/experiment.yaml`의 `context_variants`에 적은 방법과 길이를 평가해 다음을 만든다.

- `outputs/metrics/contexts.csv`: 방법과 입력 길이별 전체 점수, 예측 시간
- `outputs/metrics/contexts_datasets.csv`: 방법, 입력 길이, 데이터셋별 점수
- `outputs/metrics/contexts_pairs.csv`: 규약의 길이와의 짝 비교(전체, 주기 단위별)
- `outputs/reports/contexts.md`: 위 내용을 모은 보고서

실행: uv run python -m tsfm_lab.experiments.evaluate_contexts
"""

import json

import numpy as np
import pandas as pd

from tsfm_lab.common.data import dataset_names, load_yaml, season_of
from tsfm_lab.common.paths import METRIC_DIR, PREDICTION_DIR, REPORT_DIR
from tsfm_lab.experiments.evaluate import (
    evaluate_dataset,
    overall_scores,
    relative_scores,
    run_info,
)
from tsfm_lab.experiments.paired import available, compare, window_scores
from tsfm_lab.experiments.run_forecast import default_context


def info_of(model: str) -> dict:
    path = next((PREDICTION_DIR / model).glob("*.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def kind_of(model: str) -> str:
    return info_of(model)["kind"]


def main() -> None:
    cfg = load_yaml("experiment.yaml")
    datasets = dataset_names()
    reference = cfg["reference"]
    excluded = cfg.get("sensitivity_exclude", [])
    rng = np.random.default_rng(cfg["seed"])
    samples = int(cfg["bootstrap_samples"])

    # 방법마다 (실행 이름, 입력 길이)의 목록. 첫 항목이 규약의 길이다.
    runs: dict[str, list[tuple[str, int]]] = {}
    skipped = []
    for model, lengths in cfg["context_variants"].items():
        if not available(model, datasets):
            skipped.append(model)
            continue
        runs[model] = [(model, default_context(kind_of(model), cfg))]
        for length in lengths:
            name = f"{model}@ctx{length}"
            if available(name, datasets):
                runs[model].append((name, length))
            else:
                skipped.append(name)
    names = [name for members in runs.values() for name, _ in members]
    base_of = {name: model for model, members in runs.items() for name, _ in members}
    length_of = {name: length for members in runs.values() for name, length in members}

    # 입력 길이를 맞춘 표에는 길이를 바꾸지 않은 방법도 규약의 길이 자리에 함께 적는다.
    others = [
        m
        for m in [*cfg["baselines"], *cfg["models"]]
        if m not in runs and m != reference and available(m, datasets)
    ]

    tasks = pd.DataFrame(
        [
            row
            for m in [reference, *names, *others]
            for d in datasets
            for row in evaluate_dataset(m, d, cfg)
        ]
    )
    per_dataset = relative_scores(tasks, reference)
    per_dataset = per_dataset[per_dataset["model"] != reference]
    overall = overall_scores(per_dataset).merge(run_info([*names, *others]), on="model")
    partial = overall_scores(per_dataset[~per_dataset["dataset"].isin(excluded)])
    overall = overall.merge(
        partial.rename(
            columns={"rel_mase": "rel_mase_excl", "rel_wql": "rel_wql_excl"}
        ),
        on="model",
    )
    for name in others:
        base_of[name] = name
        length_of[name] = default_context(kind_of(name), cfg)
    overall.insert(1, "method", overall["model"].map(base_of))
    overall.insert(2, "context", overall["model"].map(length_of))
    per_dataset = per_dataset.assign(
        method=per_dataset["model"].map(base_of),
        context=per_dataset["model"].map(length_of),
    )

    scores = {
        m: pd.concat([window_scores(m, d, cfg) for d in datasets], ignore_index=True)
        for m in names
    }
    # 주기 단위별 묶음. 한 주기의 길이가 같은 구간끼리 모은다.
    first = scores[names[0]]
    season = first["freq"].map(lambda f: season_of(f, cfg))
    groups = {"전체": np.ones(len(first), dtype=bool)}
    for value in sorted(season.unique(), reverse=True):
        freqs = ", ".join(sorted(first.loc[season == value, "freq"].unique()))
        groups[f"{freqs} (한 주기 {value})"] = (season == value).to_numpy()

    pairs = []
    for model, members in runs.items():
        base = members[0][0]
        for name, length in members[1:]:
            for label, mask in groups.items():
                a = scores[name].loc[mask].reset_index(drop=True)
                b = scores[base].loc[mask].reset_index(drop=True)
                row = compare(a, b, samples, rng)
                if not info_of(base)["probabilistic"]:
                    # 점 예측만 내는 모델은 확률 예측 지표를 비운다.
                    row.update(wql_ratio=np.nan, wql_low=np.nan, wql_high=np.nan)
                pairs.append(
                    {
                        "method": model,
                        "context": length,
                        "base_context": members[0][1],
                        "group": label,
                        **row,
                    }
                )
    pairs = pd.DataFrame(pairs)

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    overall.to_csv(METRIC_DIR / "contexts.csv", index=False, float_format="%.6g")
    per_dataset.to_csv(
        METRIC_DIR / "contexts_datasets.csv", index=False, float_format="%.6g"
    )
    pairs.to_csv(METRIC_DIR / "contexts_pairs.csv", index=False, float_format="%.6g")

    def ratio(row: pd.Series, metric: str) -> str:
        if not np.isfinite(row[f"{metric}_ratio"]):
            return ""
        return (
            f"{row[f'{metric}_ratio']:.3f} "
            f"({row[f'{metric}_low']:.3f} ~ {row[f'{metric}_high']:.3f})"
        )

    def by_length(column: str) -> pd.DataFrame:
        table = overall.pivot(index="method", columns="context", values=column)
        order = [m for m in [*cfg["baselines"], *cfg["models"]] if m in table.index]
        return table.loc[order].map(lambda v: f"{v:.3f}" if np.isfinite(v) else "")

    def pair_table(rows: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "방법": rows["method"],
                "입력 길이": rows["context"],
                "비교 대상": rows["base_context"],
                "MASE의 비 (95% 구간)": [ratio(r, "mase") for _, r in rows.iterrows()],
                "WQL의 비 (95% 구간)": [ratio(r, "wql") for _, r in rows.iterrows()],
                "MASE가 더 낮은 구간": rows["win_rate"].map(lambda v: f"{v:.1%}"),
                "평가 구간 수": rows["windows"],
            }
        )

    timing = overall[overall["model"].isin(names)][
        ["method", "context", "seconds", "ms_per_window"]
    ]
    report = [
        "# 입력 길이별 결과",
        "",
        "`uv run python -m tsfm_lab.experiments.evaluate_contexts`가 만든 파일이다. 직접 고치지 않는다.",
        "",
        f"값은 `{reference}` 대비 상대 점수이고 낮을수록 정확하다. 기준 방법과 평가 구간, "
        "MASE의 분모는 입력 길이와 무관하게 메인 결과와 같다. 열은 모델에 넣은 과거 값의 개수다.",
        "",
        "## 입력 길이별 상대 MASE",
        "",
        by_length("rel_mase").to_markdown(),
        "",
        "## 입력 길이별 상대 WQL",
        "",
        by_length("rel_wql").to_markdown(),
        "",
        f"## {', '.join(excluded)}을 뺀 상대 MASE",
        "",
        by_length("rel_mase_excl").to_markdown(),
        "",
        f"## {', '.join(excluded)}을 뺀 상대 WQL",
        "",
        by_length("rel_wql_excl").to_markdown(),
        "",
        "## 규약의 길이와의 짝 비교",
        "",
        "비는 그 입력 길이의 전체 점수를 `비교 대상` 길이의 전체 점수로 나눈 값이다. "
        "1보다 작으면 그 입력 길이가 더 정확하다. 구간은 과제 안에서 평가 구간을 "
        f"{samples}번 다시 뽑아 구한 95% 범위이고, 1을 포함하면 차이가 있다고 말할 수 없다. "
        "`평가 구간 수`는 두 길이 모두에서 MASE가 계산되는 구간의 수다.",
        "",
        pair_table(pairs[pairs["group"] == "전체"]).to_markdown(index=False),
        "",
        "## 주기 단위별 짝 비교",
        "",
        "같은 비교를 한 주기의 길이가 같은 평가 구간끼리 묶어 다시 한 것이다.",
        "",
    ]
    for label in list(groups)[1:]:
        report += [
            f"### {label}",
            "",
            pair_table(pairs[pairs["group"] == label]).to_markdown(index=False),
            "",
        ]
    report += [
        "## 예측 시간",
        "",
        timing.to_markdown(index=False),
        "",
        "`seconds`는 예측 함수 호출에 걸린 시간의 합이다.",
        "",
    ]
    if skipped:
        report += ["예측값이 없어 뺀 실행: " + ", ".join(skipped), ""]
    (REPORT_DIR / "contexts.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
