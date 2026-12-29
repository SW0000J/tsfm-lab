"""같은 묶음의 다른 변수를 함께 넣은 실행을 변수 하나만 넣은 결과와 비교한다.

`configs/experiment.yaml`의 `multivariate.models`에 적은 모델마다 다음 실행을 읽는다.

- `<모델>`: 대상 변수만 넣은 메인 결과
- `<모델>@mv`: 같은 묶음의 변수를 함께 넣은 결과
- `<모델>@mvshuffle`: 다른 묶음의 변수를 넣은 대조 결과
- `<모델>@mvpermute`: 같은 묶음의 변수를 시간 순서만 뒤섞어 넣은 대조 결과
- `<모델>@seed1`: 대상 변수만 넣고 시드만 바꾼 결과. 표본에 따른 흔들림의 크기를 본다

만드는 파일은 `outputs/metrics/multivariate.csv`, `multivariate_datasets.csv`,
`multivariate_pairs.csv`, `multivariate_correlation.csv`와
`outputs/reports/multivariate.md`다.

실행: uv run python -m tsfm_lab.experiments.evaluate_multivariate
"""

import numpy as np
import pandas as pd

from tsfm_lab.common.data import dataset_names, load_companions, load_yaml
from tsfm_lab.common.paths import METRIC_DIR, REPORT_DIR
from tsfm_lab.experiments.evaluate import (
    evaluate_dataset,
    overall_scores,
    relative_scores,
    run_info,
)
from tsfm_lab.experiments.paired import available, compare, window_scores
from tsfm_lab.experiments.run_forecast import collect_windows

INPUT = {
    "": "대상 변수만",
    "@mv": "같은 묶음의 변수",
    "@mvshuffle": "다른 묶음의 변수",
    "@mvpermute": "순서를 섞은 변수",
    "@seed1": "대상 변수만 (시드 변경)",
}
# (비교하는 실행, 비교 대상, 묶음별로도 나눠 볼지)
PAIRS = [
    ("@mv", "", True),
    ("@mvshuffle", "", True),
    ("@mv", "@mvshuffle", True),
    ("@mvpermute", "", True),
    ("@mv", "@mvpermute", True),
    ("@seed1", "", False),
]


def extra_runs(count: int) -> tuple[dict[str, str], list[tuple]]:
    """설정보다 많은 변수를 넣은 실행의 이름표와 비교 쌍."""
    own, other = f"@mv{count}", f"@mvshuffle{count}"
    labels = {
        own: f"같은 묶음의 변수 (최대 {count}개)",
        other: f"다른 묶음의 변수 (최대 {count}개)",
    }
    return labels, [
        (own, "", "datasets"),
        (other, "", False),
        (own, other, False),
        (own, "@mv", False),
    ]


def main() -> None:
    cfg = load_yaml("experiment.yaml")
    datasets = dataset_names()
    reference = cfg["reference"]
    rng = np.random.default_rng(cfg["seed"])
    samples = int(cfg["bootstrap_samples"])

    runs: dict[str, list[str]] = {}
    skipped = []
    labels = dict(INPUT)
    pair_list = list(PAIRS)
    for model in cfg["multivariate"]["models"]:
        found = []
        wanted = list(INPUT)
        for count in cfg["multivariate"].get("extra_variates", {}).get(model, []):
            more, pairs_more = extra_runs(int(count))
            labels.update(more)
            pair_list += [p for p in pairs_more if p not in pair_list]
            wanted += list(more)
        for suffix in wanted:
            if available(model + suffix, datasets):
                found.append(suffix)
            else:
                skipped.append(model + suffix)
        if "" in found and "@mv" in found:
            runs[model] = found
    names = [model + suffix for model, found in runs.items() for suffix in found]

    tasks = pd.DataFrame(
        [
            row
            for m in [reference, *names]
            for d in datasets
            for row in evaluate_dataset(m, d, cfg)
        ]
    )
    per_dataset = relative_scores(tasks, reference)
    per_dataset = per_dataset[per_dataset["model"] != reference]
    overall = overall_scores(per_dataset).merge(run_info(names), on="model")
    for table in (overall, per_dataset):
        table.insert(1, "method", table["model"].str.partition("@")[0])
        table.insert(
            2,
            "input",
            table["model"].map(lambda m: labels[m[len(m.partition("@")[0]) :]]),
        )

    # 평가 구간마다 모델에 넣은 변수의 수(대상 변수 포함)와, 넣은 변수가 대상 변수와
    # 얼마나 함께 움직이는지. 대조 실행이 무엇을 가리는지 읽을 때 필요하다.
    variates = []
    related = []
    length = int(cfg["context_length"])
    kinds = {
        "같은 묶음의 변수": {},
        "다른 묶음의 변수": {"shuffle": True},
        "순서를 섞은 변수": {"permute": True},
    }
    for d in datasets:
        windows = collect_windows(d, cfg)
        row = {"dataset": d}
        for kind, options in kinds.items():
            companions = load_companions(d, cfg, **options)
            values = []
            for window in windows:
                found = companions.get(window.series.series_id)
                if not options:
                    variates.append(1 + (0 if found is None else found.values.shape[0]))
                if found is None:
                    continue
                target = window.history(length)
                for other in found.history(window, length):
                    if np.std(target) > 0 and np.std(other) > 0:
                        values.append(abs(np.corrcoef(target, other)[0, 1]))
            row[kind] = float(np.median(values)) if values else np.nan
        related.append(row)
    variates = np.asarray(variates)
    related = pd.DataFrame(related)

    scores = {
        m: pd.concat([window_scores(m, d, cfg) for d in datasets], ignore_index=True)
        for m in names
    }
    first = scores[names[0]]
    groups = {"전체": np.ones(len(first), dtype=bool)}
    for d in datasets:
        groups[d] = (first["dataset"] == d).to_numpy()
    for count in sorted(set(variates.tolist())):
        groups[f"변수 {count}개를 넣은 구간"] = variates == count

    pairs = []
    for model, found in runs.items():
        for a, b, detailed in pair_list:
            if a not in found or b not in found:
                continue
            for label, mask in groups.items():
                if label != "전체" and not detailed:
                    continue
                # 변수 개수별 묶음은 설정의 상한으로 센 것이라 다른 상한의 실행에는 맞지 않는다.
                if detailed == "datasets" and label not in ("전체", *datasets):
                    continue
                row = compare(
                    scores[model + a].loc[mask].reset_index(drop=True),
                    scores[model + b].loc[mask].reset_index(drop=True),
                    samples,
                    rng,
                )
                pairs.append(
                    {
                        "method": model,
                        "input": labels[a],
                        "base_input": labels[b],
                        "group": label,
                        **row,
                    }
                )
    pairs = pd.DataFrame(pairs)

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    overall.to_csv(METRIC_DIR / "multivariate.csv", index=False, float_format="%.6g")
    per_dataset.to_csv(
        METRIC_DIR / "multivariate_datasets.csv", index=False, float_format="%.6g"
    )
    pairs.to_csv(
        METRIC_DIR / "multivariate_pairs.csv", index=False, float_format="%.6g"
    )
    related.to_csv(
        METRIC_DIR / "multivariate_correlation.csv", index=False, float_format="%.3g"
    )

    def ratio(row: pd.Series, metric: str) -> str:
        if not np.isfinite(row[f"{metric}_ratio"]):
            return ""
        return (
            f"{row[f'{metric}_ratio']:.3f} "
            f"({row[f'{metric}_low']:.3f} ~ {row[f'{metric}_high']:.3f})"
        )

    def pair_table(rows: pd.DataFrame, first_column: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                first_column: rows[
                    "group" if first_column == "묶음" else "method"
                ].to_numpy(),
                "넣은 변수": rows["input"].to_numpy(),
                "비교 대상": rows["base_input"].to_numpy(),
                "MASE의 비 (95% 구간)": [ratio(r, "mase") for _, r in rows.iterrows()],
                "WQL의 비 (95% 구간)": [ratio(r, "wql") for _, r in rows.iterrows()],
                "MASE가 더 낮은 구간": rows["win_rate"].map(lambda v: f"{v:.1%}"),
                "평가 구간 수": rows["windows"].to_numpy(),
            }
        )

    summary = overall[
        ["method", "input", "rel_mase", "rel_wql", "seconds", "ms_per_window"]
    ]
    wide = per_dataset.pivot(index=["method", "input"], columns="dataset")
    limit = int(cfg["multivariate"]["max_variates"])
    report = [
        "# 다변량 입력 결과",
        "",
        "`uv run python -m tsfm_lab.experiments.evaluate_multivariate`가 만든 파일이다. 직접 고치지 않는다.",
        "",
        f"값은 `{reference}` 대비 상대 점수이고 낮을수록 정확하다. 평가 구간, 지표, 입력 길이는 "
        "메인 결과와 같고, 모델에 함께 넣는 변수만 다르다. 점수는 대상 변수의 예측에만 매긴다. "
        f"한 번에 넣는 변수는 대상 변수를 포함해 최대 {limit}개다. 이름에 다른 개수가 적힌 "
        "실행은 그 개수까지 넣은 것이다.",
        "",
        "## 전체 점수",
        "",
        summary.to_markdown(index=False, floatfmt=".3f"),
        "",
        "`seconds`는 예측 함수 호출에 걸린 시간의 합이다.",
        "",
        "## 데이터셋별 상대 MASE",
        "",
        wide["rel_mase"][datasets].to_markdown(floatfmt=".3f"),
        "",
        "## 데이터셋별 상대 WQL",
        "",
        wide["rel_wql"][datasets].to_markdown(floatfmt=".3f"),
        "",
        "## 넣은 변수와 대상 변수의 상관",
        "",
        "입력으로 넣은 과거 구간에서 대상 변수와 함께 넣은 변수의 상관계수를 구하고, 그 "
        "절댓값의 중앙값을 적었다. 값이 변하지 않는 구간은 뺐다. 직선 관계만 재는 값이어서 "
        "시차가 있는 관계는 잡지 못한다. `다른 묶음의 변수`는 같은 시각의 값을 넣으므로 "
        "대상 변수와 상관이 있을 수 있다.",
        "",
        related.to_markdown(index=False, floatfmt=".2f"),
        "",
        "## 짝 비교",
        "",
        "비는 `넣은 변수`의 전체 점수를 `비교 대상`의 전체 점수로 나눈 값이다. 1보다 작으면 "
        "`넣은 변수` 쪽이 더 정확하다. 구간은 과제 안에서 평가 구간을 "
        f"{samples}번 다시 뽑아 구한 95% 범위이고, 1을 포함하면 차이가 있다고 말할 수 없다. "
        "같은 시계열의 평가 구간은 서로 닮아 있어 실제 범위는 이보다 넓을 수 있다. "
        "`평가 구간 수`는 두 실행 모두에서 MASE가 계산되는 구간의 수다.",
        "",
        pair_table(pairs[pairs["group"] == "전체"], "방법").to_markdown(index=False),
        "",
        "## 묶음별 짝 비교",
        "",
        "같은 비교를 데이터셋별로, 그리고 모델에 넣은 변수의 수(대상 변수 포함)별로 다시 한 것이다. "
        "범위를 여러 개 냈으므로 그 가운데 몇 개는 차이가 없어도 1을 벗어날 수 있다. "
        "변수의 수는 데이터셋에 따라 정해지므로, 변수의 수에 따른 차이와 데이터셋에 따른 "
        "차이를 가를 수 없다.",
        "",
    ]
    for model in runs:
        rows = pairs[(pairs["method"] == model) & (pairs["group"] != "전체")]
        report += [
            f"### {model}",
            "",
            pair_table(rows, "묶음").to_markdown(index=False),
            "",
        ]
    if skipped:
        report += ["예측값이 없어 뺀 실행: " + ", ".join(skipped), ""]
    (REPORT_DIR / "multivariate.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
