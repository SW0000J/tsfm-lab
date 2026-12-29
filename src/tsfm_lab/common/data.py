"""데이터셋을 단변량 시계열 목록으로 읽고 평가 구간을 나눈다.

모든 환경(공통, 모델별)에서 같은 시계열과 같은 평가 구간이 나와야 하므로
표본 추출은 설정의 시드만 쓰고, 순서는 이름으로 정렬해 고정한다.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import yaml

from tsfm_lab.common.paths import CONFIG_DIR, DATA_DIR


@dataclass(frozen=True)
class Series:
    """단변량 시계열 하나."""

    dataset: str
    task: str  # 점수를 따로 내는 단위. 보통 데이터셋 이름과 같다.
    series_id: str
    freq: str  # 예: "5T", "10S", "H"
    values: np.ndarray  # float64, 결측값은 NaN


@dataclass(frozen=True)
class Window:
    """평가 구간 하나. values[:start]가 과거, values[start:start+horizon]이 정답."""

    series: Series
    index: int
    start: int
    horizon: int

    @property
    def key(self) -> str:
        return f"{self.series.series_id}#{self.index}"

    @property
    def target(self) -> np.ndarray:
        return self.series.values[self.start : self.start + self.horizon]

    def history(self, length: int | None = None) -> np.ndarray:
        """예측 시작 직전까지의 값. 결측값은 채워서 돌려준다."""
        begin = 0 if length is None else max(0, self.start - length)
        return fill_missing(self.series.values[begin : self.start])


def load_yaml(name: str) -> dict[str, Any]:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_freq(freq: str) -> tuple[int, str]:
    """ "5T" -> (5, "T"). 분 단위는 pandas의 "min" 표기도 받는다."""
    m = re.fullmatch(r"(\d*)([A-Za-z]+)", freq)
    if not m:
        raise ValueError(f"주기를 해석할 수 없음: {freq}")
    unit = {"MIN": "T", "T": "T", "S": "S", "H": "H", "D": "D"}.get(m.group(2).upper())
    if unit is None:
        raise ValueError(f"지원하지 않는 주기 단위: {freq}")
    return int(m.group(1) or 1), unit


def horizon_of(freq: str, cfg: dict[str, Any]) -> int:
    return int(cfg["horizon"][split_freq(freq)[1]])


def season_of(freq: str, cfg: dict[str, Any]) -> int:
    n, unit = split_freq(freq)
    return max(1, int(cfg["season_base"][unit]) // n)


def fill_missing(values: np.ndarray) -> np.ndarray:
    """결측값을 직전 값으로 채운다. 맨 앞의 결측값은 처음 나온 값으로 채운다."""
    if not np.isnan(values).any():
        return values
    s = pd.Series(values).ffill().bfill()
    return s.fillna(0.0).to_numpy(dtype=np.float64)


def _read_arrow(directory: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.arrow")):
        with pa.OSFile(str(path), "rb") as f:
            try:
                table = pa.ipc.open_stream(f).read_all()
            except pa.ArrowInvalid:
                f.seek(0)
                table = pa.ipc.open_file(f).read_all()
        rows.extend(table.select(["item_id", "freq", "target"]).to_pylist())
    return rows


def _variates(row: dict[str, Any]) -> np.ndarray:
    target = np.asarray(row["target"], dtype=np.float64)
    return target[None, :] if target.ndim == 1 else target


def _choose(n: int, k: int | None, rng: np.random.Generator) -> list[int]:
    if k is None or n <= k:
        return list(range(n))
    return sorted(rng.choice(n, size=k, replace=False).tolist())


def _load_arrow_dataset(
    name: str, spec: dict[str, Any], rng: np.random.Generator
) -> list[Series]:
    root = DATA_DIR / spec["path"]
    if spec["kind"] == "boom":
        items = sorted(json.loads((DATA_DIR / spec["item_list"]).read_text("utf-8")))
        rows = [(item, row) for item in items for row in _read_arrow(root / item)]
    else:
        rows = [(str(row["item_id"]), row) for row in _read_arrow(root)]
    rows.sort(key=lambda pair: pair[0])

    per_item = spec.get("max_variates_per_item")
    out: list[Series] = []
    for item, row in rows:
        variates = _variates(row)
        for v in _choose(len(variates), per_item, rng):
            out.append(
                Series(
                    dataset=name,
                    task=f"{name}/{item}" if spec.get("task_per_item") else name,
                    series_id=f"{item}/v{v}",
                    freq=str(row["freq"]),
                    values=variates[v],
                )
            )
    return [out[i] for i in _choose(len(out), spec.get("max_series"), rng)]


def _load_huawei(name: str, spec: dict[str, Any]) -> list[Series]:
    out: list[Series] = []
    for path in sorted((DATA_DIR / spec["path"]).rglob("datacentre_*.csv")):
        frame = pd.read_csv(path)
        for column in frame.columns[1:]:
            out.append(
                Series(
                    dataset=name,
                    task=f"{name}/{path.stem}",
                    series_id=f"{path.stem}/{column}",
                    freq="5T",
                    values=frame[column].to_numpy(dtype=np.float64),
                )
            )
    return out


@dataclass(frozen=True)
class Companions:
    """대상 변수 하나와 함께 모델에 넣는 동반 변수들.

    values는 [변수, 시점]이다. 대상 변수의 시점 t는 values의 t + offset에 해당한다.
    같은 묶음의 변수는 offset이 0이고, 다른 묶음에서 가져온 변수는 끝을 맞춘다.
    permute에 시드를 주면 잘라 낸 과거의 시간 순서를 뒤섞는다. 값의 분포는 그대로이고
    대상 변수와의 시간 관계만 없어진다.
    """

    values: np.ndarray
    offset: int
    permute: int | None = None

    def history(self, window: Window, length: int) -> np.ndarray:
        """평가 구간의 과거와 같은 자리의 값. [변수, 길이]. 결측값은 채운다."""
        begin = max(0, window.start - length)
        lo, hi = begin + self.offset, window.start + self.offset
        if lo < 0:
            raise ValueError(f"{window.key}: 동반 변수의 과거가 모자람")
        past = np.stack([fill_missing(row[lo:hi]) for row in self.values])
        if self.permute is not None:
            rng = np.random.default_rng([self.permute, window.start])
            past = np.stack([rng.permutation(row) for row in past])
        return past


def _load_groups(name: str) -> dict[str, tuple[str, dict[str, np.ndarray]]]:
    """묶음 이름 -> (주기, 변수 이름 -> 값). 변수 이름은 series_id의 마지막 조각이다."""
    spec = load_yaml("datasets.yaml")[name]
    groups: dict[str, tuple[str, dict[str, np.ndarray]]] = {}
    if spec["kind"] == "huawei":
        for path in sorted((DATA_DIR / spec["path"]).rglob("datacentre_*.csv")):
            frame = pd.read_csv(path)
            groups[path.stem] = (
                "5T",
                {c: frame[c].to_numpy(dtype=np.float64) for c in frame.columns[1:]},
            )
        return groups
    root = DATA_DIR / spec["path"]
    if spec["kind"] == "boom":
        items = sorted(json.loads((DATA_DIR / spec["item_list"]).read_text("utf-8")))
        rows = [(item, row) for item in items for row in _read_arrow(root / item)]
    else:
        rows = [(str(row["item_id"]), row) for row in _read_arrow(root)]
    for item, row in rows:
        variates = _variates(row)
        groups[item] = (
            str(row["freq"]),
            {f"v{v}": variates[v] for v in range(len(variates))},
        )
    return groups


def load_companions(
    name: str,
    cfg: dict[str, Any],
    shuffle: bool = False,
    max_variates: int | None = None,
    permute: bool = False,
) -> dict[str, Companions]:
    """평가하는 시계열마다 동반 변수를 고른다. series_id -> Companions.

    대상 변수와 같은 묶음에서 `multivariate.max_variates - 1`개까지 시드를 고정해 고른다.
    max_variates를 주면 설정 대신 그 값을 쓴다.
    값이 전부 결측인 변수는 고르지 않는다. shuffle이면 같은 개수를 주기가 같은 다른
    묶음에서 가져온다. 같은 데이터셋에 그런 묶음이 없으면 다른 데이터셋에서 찾는다.
    permute이면 같은 묶음의 같은 변수를 고르되, 과거의 시간 순서를 뒤섞어 넣는다.
    """
    limit = int(max_variates or cfg["multivariate"]["max_variates"]) - 1
    own = _load_groups(name)
    pool: list[tuple[str, str, str, dict[str, np.ndarray]]] | None = None
    out: dict[str, Companions] = {}
    for series in load_dataset(name, cfg):
        item, variate = series.series_id.rsplit("/", 1)
        rng = np.random.default_rng(
            [int(cfg["seed"]), *series.series_id.encode("utf-8")]
        )
        members = {
            k: v
            for k, v in own[item][1].items()
            if k != variate and not np.isnan(v).all()
        }
        names = sorted(members)
        chosen = [names[i] for i in _choose(len(names), limit, rng)]
        if not shuffle:
            values = np.stack([members[k] for k in chosen]) if chosen else None
            if values is not None:
                out[series.series_id] = Companions(
                    values, 0, int(rng.integers(2**31)) if permute else None
                )
            continue
        if not chosen:
            continue
        if pool is None:
            # 같은 데이터셋의 묶음을 먼저, 그다음 다른 데이터셋의 묶음을 후보로 둔다.
            pool = [(name, i, f, g) for i, (f, g) in own.items()]
            for other in dataset_names():
                if other != name:
                    pool += [
                        (other, i, f, g) for i, (f, g) in _load_groups(other).items()
                    ]
        total = len(series.values)
        # 끝을 맞췄을 때 가장 이른 평가 구간의 과거가 다 들어가야 한다.
        first = make_windows(series, cfg)[0].start
        needed = total - max(0, first - int(cfg["context_length"]))
        donors = []
        for source, donor_item, freq, group in pool:
            if (source, donor_item) == (name, item) or freq != series.freq:
                continue
            usable = sorted(
                k
                for k, v in group.items()
                if len(v) >= needed and not np.isnan(v).all()
            )
            if len(usable) >= len(chosen):
                donors.append((source, donor_item, group, usable))
        if not donors:
            raise ValueError(f"{series.series_id}: 대조에 쓸 다른 묶음이 없음")
        # 후보는 같은 데이터셋이 앞에 있다. 같은 데이터셋의 후보가 있으면 그 안에서만 고른다.
        same = [d for d in donors if d[0] == name]
        candidates = same or [d for d in donors if d[0] == donors[0][0]]
        _, _, group, usable = candidates[int(rng.integers(len(candidates)))]
        picked = [usable[i] for i in _choose(len(usable), len(chosen), rng)]
        length = min(len(group[k]) for k in picked)
        values = np.stack([group[k][-length:] for k in picked])
        out[series.series_id] = Companions(values, length - total)
    return out


def load_dataset(name: str, cfg: dict[str, Any]) -> list[Series]:
    """데이터셋을 단변량 시계열 목록으로 읽는다. 값이 전부 결측인 시계열은 뺀다."""
    spec = load_yaml("datasets.yaml")[name]
    # 데이터셋마다 난수열을 따로 두어, 데이터셋을 더하거나 빼도 표본이 바뀌지 않게 한다.
    rng = np.random.default_rng([int(cfg["seed"]), *name.encode("utf-8")])
    if spec["kind"] == "huawei":
        series = _load_huawei(name, spec)
    else:
        series = _load_arrow_dataset(name, spec, rng)
    return [s for s in series if not np.isnan(s.values).all()]


def make_windows(series: Series, cfg: dict[str, Any]) -> list[Window]:
    """시계열 끝에서부터 겹치지 않는 평가 구간을 만든다."""
    horizon = horizon_of(series.freq, cfg)
    total = len(series.values)
    count = int(cfg["test_fraction"] * total / horizon)
    count = max(1, min(int(cfg["max_windows"]), count))
    windows = []
    for i in range(count):
        start = total - (count - i) * horizon
        # 과거가 예측 길이보다 짧으면 평가하지 않는다.
        if start >= horizon:
            windows.append(Window(series, i, start, horizon))
    return windows


def dataset_names() -> list[str]:
    return list(load_yaml("datasets.yaml"))
