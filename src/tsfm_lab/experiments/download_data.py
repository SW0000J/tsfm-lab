"""평가 데이터를 `data/` 아래로 내려받는다.

`data/`는 저장소에 올리지 않는다. 이미 받은 파일은 다시 받지 않는다.

실행: uv run python -m tsfm_lab.experiments.download_data
"""

import json
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

from tsfm_lab.common.paths import DATA_DIR

GIFT_EVAL_REPO = "Salesforce/GiftEval"
GIFT_EVAL_PATTERNS = ["bitbrains_*/**", "bizitobs_*/**"]

BOOM_REPO = "Datadog/BOOM"
# BOOMLET은 BOOM의 2,807개 중 32개를 고른 부분집합이다. 목록은 Toto 저장소에 있다.
BOOMLET_LIST_URL = (
    "https://raw.githubusercontent.com/DataDog/toto/main/boom/boomlet_properties.json"
)

HUAWEI_URL = (
    "https://raw.githubusercontent.com/sir-lab/time-series-fm-dataset/main/data/"
    "datacentre_{n}.zip"
)


def _fetch(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - 고정된 https 주소
        dest.write_bytes(resp.read())


def download_gift_eval() -> None:
    snapshot_download(
        GIFT_EVAL_REPO,
        repo_type="dataset",
        allow_patterns=GIFT_EVAL_PATTERNS,
        local_dir=DATA_DIR / "gift_eval",
    )


def download_boomlet() -> None:
    props = DATA_DIR / "boom_meta" / "boomlet_properties.json"
    _fetch(BOOMLET_LIST_URL, props)
    names = list(json.loads(props.read_text(encoding="utf-8")))
    snapshot_download(
        BOOM_REPO,
        repo_type="dataset",
        allow_patterns=[f"{name}/*" for name in names],
        local_dir=DATA_DIR / "boom",
    )


def download_huawei() -> None:
    out = DATA_DIR / "huawei"
    for n in range(1, 5):
        archive = out / f"datacentre_{n}.zip"
        _fetch(HUAWEI_URL.format(n=n), archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(out)


def main() -> None:
    for name, func in [
        ("GIFT-Eval (Bitbrains, BizITObs)", download_gift_eval),
        ("BOOMLET", download_boomlet),
        ("Huawei 서버리스 요청", download_huawei),
    ]:
        print(f"받는 중: {name}")
        func()
    print(f"완료: {DATA_DIR}")


if __name__ == "__main__":
    main()
