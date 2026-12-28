"""가중치를 불러와 파라미터 수와 리비전을 `outputs/metrics/weights/<방법>.json`에 적는다.

예측은 하지 않는다. 모델 전용 환경에서 실행한다.

실행: .venv-moirai/Scripts/python.exe -m tsfm_lab.experiments.describe_weights moirai-base
"""

import json
import sys

from tsfm_lab.common.interface import build_forecaster
from tsfm_lab.common.paths import METRIC_DIR
from tsfm_lab.common.weights import cached_revision, count_parameters


def main() -> None:
    out_dir = METRIC_DIR / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:]:
        forecaster = build_forecaster(name)
        info = {
            "model": name,
            "weights": forecaster.weights,
            "revision": cached_revision(forecaster.weights),
            "parameters": count_parameters(forecaster),
        }
        (out_dir / f"{name}.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
