"""같은 계열에서 크기만 다른 가중치의 결과를 비교한다.

`configs/experiment.yaml`의 `size_variants`에 적은 방법을 평가해 다음을 만든다.

- `outputs/metrics/sizes.csv`: 크기별 전체 점수, 파라미터 수, 예측 시간
- `outputs/metrics/sizes_datasets.csv`: 크기별·데이터셋별 점수
- `outputs/metrics/sizes_pairs.csv`: 이웃한 두 크기의 짝 비교
- `outputs/metrics/sizes_seeds.csv`: 시드에 따른 점수의 흔들림
- `outputs/reports/sizes.md`: 위 내용을 모은 보고서

실행: uv run python -m tsfm_lab.experiments.evaluate_sizes
"""

import json

import numpy as np
import pandas as pd

from tsfm_lab.common.data import dataset_names, load_yaml
from tsfm_lab.common.paths import METRIC_DIR, REPORT_DIR
from tsfm_lab.experiments.evaluate import (
    evaluate_dataset,
    overall_scores,
    relative_scores,
    run_info,
)
from tsfm_lab.experiments.paired import available, compare, window_scores


def weight_info(model: str) -> dict:
    path = METRIC_DIR / "weights" / f"{model}.json"
    if not path.exists():
        return {"parameters": 0, "revision": ""}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    cfg = load_yaml("experiment.yaml")
    datasets = dataset_names()
    reference = cfg["reference"]
    families: dict[str, list[str]] = cfg["size_variants"]
    excluded = cfg.get("sensitivity_exclude", [])
    rng = np.random.default_rng(cfg["seed"])
    samples = int(cfg["bootstrap_samples"])

    wanted = [m for members in families.values() for m in members]
    models = [m for m in wanted if available(m, datasets)]
    skipped = [m for m in wanted if m not in models]

    tasks = pd.DataFrame(
        [
            row
            for m in [reference, *models]
            for d in datasets
            for row in evaluate_dataset(m, d, cfg)
        ]
    )
    per_dataset = relative_scores(tasks, reference)
    per_dataset = per_dataset[per_dataset["model"] != reference]
    overall = overall_scores(per_dataset).merge(run_info(models), on="model")
    partial = overall_scores(per_dataset[~per_dataset["dataset"].isin(excluded)])
    overall = overall.merge(
        partial.rename(
            columns={"rel_mase": "rel_mase_excl", "rel_wql": "rel_wql_excl"}
        ),
        on="model",
    )
    family_of = {m: f for f, members in families.items() for m in members}
    overall.insert(1, "family", overall["model"].map(family_of))
    overall["parameters"] = [weight_info(m)["parameters"] for m in overall["model"]]
    overall["revision"] = [weight_info(m)["revision"] for m in overall["model"]]

    scores = {
        m: pd.concat([window_scores(m, d, cfg) for d in datasets], ignore_index=True)
        for m in models
    }

    pairs = []
    for family, members in families.items():
        present = [m for m in members if m in models]
        # 이웃한 크기끼리, 그리고 가장 작은 것과 가장 큰 것을 비교한다.
        combos = list(zip(present[:-1], present[1:], strict=True))
        if len(present) > 2:
            combos.append((present[0], present[-1]))
        for small, large in combos:
            pairs.append(
                {
                    "family": family,
                    "larger": large,
                    "smaller": small,
                    **compare(scores[large], scores[small], samples, rng),
                }
            )
    pairs = pd.DataFrame(pairs)

    # 시드만 바꾼 실행을 기본 시드의 실행과 같은 방법으로 비교한다.
    seeds = []
    check = cfg.get("seed_check")
    if check and check["model"] in models:
        base = check["model"]
        for seed in check["seeds"]:
            name = f"{base}@seed{seed}"
            if not available(name, datasets):
                skipped.append(name)
                continue
            other = pd.concat(
                [window_scores(name, d, cfg) for d in datasets], ignore_index=True
            )
            seeds.append(
                {
                    "model": base,
                    "seed": seed,
                    **compare(other, scores[base], samples, rng),
                }
            )
    seeds = pd.DataFrame(seeds)

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    overall.to_csv(METRIC_DIR / "sizes.csv", index=False, float_format="%.6g")
    per_dataset.to_csv(
        METRIC_DIR / "sizes_datasets.csv", index=False, float_format="%.6g"
    )
    pairs.to_csv(METRIC_DIR / "sizes_pairs.csv", index=False, float_format="%.6g")
    seeds.to_csv(METRIC_DIR / "sizes_seeds.csv", index=False, float_format="%.6g")

    def ratio(row: pd.Series, metric: str) -> str:
        return (
            f"{row[f'{metric}_ratio']:.3f} "
            f"({row[f'{metric}_low']:.3f} ~ {row[f'{metric}_high']:.3f})"
        )

    table = overall[
        [
            "model",
            "weights",
            "parameters",
            "rel_mase",
            "rel_wql",
            "rel_mase_excl",
            "rel_wql_excl",
            "seconds",
            "ms_per_window",
        ]
    ].copy()
    table["parameters"] = table["parameters"].map(lambda n: f"{n:,}")
    for column in ("rel_mase", "rel_wql", "rel_mase_excl", "rel_wql_excl"):
        table[column] = table[column].map(lambda v: f"{v:.3f}")
    pair_table = pd.DataFrame(
        {
            "큰 가중치": pairs["larger"],
            "작은 가중치": pairs["smaller"],
            "MASE의 비 (95% 구간)": [ratio(r, "mase") for _, r in pairs.iterrows()],
            "WQL의 비 (95% 구간)": [ratio(r, "wql") for _, r in pairs.iterrows()],
            "큰 쪽이 더 정확한 구간": pairs["win_rate"].map(lambda v: f"{v:.1%}"),
            "같은 구간": pairs["tie_rate"].map(lambda v: f"{v:.1%}"),
        }
    )
    by_dataset = per_dataset.pivot(index="model", columns="dataset", values="rel_mase")
    by_dataset_wql = per_dataset.pivot(
        index="model", columns="dataset", values="rel_wql"
    )
    report = [
        "# 가중치 크기별 결과",
        "",
        "`uv run python -m tsfm_lab.experiments.evaluate_sizes`가 만든 파일이다. 직접 고치지 않는다.",
        "",
        f"값은 `{reference}` 대비 상대 점수이고 낮을수록 정확하다. 평가 규약은 메인 결과와 같다. "
        f"`_excl` 열은 {', '.join(excluded)}을 뺀 점수다.",
        "",
        "## 크기별 전체 점수",
        "",
        table.to_markdown(index=False),
        "",
        "`seconds`는 예측 함수 호출에 걸린 시간의 합이다.",
        "",
        "## 데이터셋별 상대 MASE",
        "",
        by_dataset.loc[models, datasets].map(lambda v: f"{v:.3f}").to_markdown(),
        "",
        "## 데이터셋별 상대 WQL",
        "",
        by_dataset_wql.loc[models, datasets].map(lambda v: f"{v:.3f}").to_markdown(),
        "",
        "## 짝 비교",
        "",
        "비는 큰 가중치의 전체 점수를 작은 가중치의 전체 점수로 나눈 값이다. 1보다 작으면 "
        "큰 가중치가 더 정확하다. 구간은 과제 안에서 평가 구간을 "
        f"{samples}번 다시 뽑아 구한 95% 범위이고, 1을 포함하면 차이가 있다고 말할 수 없다. "
        "오른쪽 두 열은 같은 평가 구간에서 두 가중치의 MASE를 비교한 비율이다.",
        "",
        pair_table.to_markdown(index=False),
        "",
    ]
    if len(seeds):
        seed_table = pd.DataFrame(
            {
                "방법": seeds["model"],
                "시드": seeds["seed"],
                "MASE의 비 (95% 구간)": [ratio(r, "mase") for _, r in seeds.iterrows()],
                "WQL의 비 (95% 구간)": [ratio(r, "wql") for _, r in seeds.iterrows()],
            }
        )
        report += [
            "## 시드에 따른 흔들림",
            "",
            "가중치는 같고 난수 시드만 바꾼 실행을 기본 시드(0)의 실행으로 나눈 비다. "
            "크기 간의 차이가 이 폭보다 작으면 표본 추출의 영향과 구분할 수 없다.",
            "",
            seed_table.to_markdown(index=False),
            "",
        ]
    if skipped:
        report += ["예측값이 없어 뺀 방법: " + ", ".join(skipped), ""]
    (REPORT_DIR / "sizes.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
