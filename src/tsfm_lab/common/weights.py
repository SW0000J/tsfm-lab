"""불러온 가중치의 정보를 구한다. 모델 전용 환경에서만 쓴다."""


def count_parameters(forecaster) -> int:
    """예측기가 들고 있는 신경망의 파라미터 수. 같은 파라미터는 한 번만 센다."""
    import torch

    seen: dict[int, int] = {}

    def visit(value, depth: int) -> None:
        if isinstance(value, torch.nn.Module):
            for parameter in value.parameters():
                seen[id(parameter)] = parameter.numel()
        elif depth < 2 and hasattr(value, "__dict__"):
            # 파이프라인처럼 신경망을 속성으로 감싼 객체.
            for inner in vars(value).values():
                visit(inner, depth + 1)

    for value in vars(forecaster).values():
        visit(value, 0)
    return sum(seen.values())


def cached_revision(repo: str) -> str:
    """Hugging Face 캐시에 있는 가중치의 리비전(커밋 해시). 알 수 없으면 빈 문자열."""
    try:
        from huggingface_hub import snapshot_download

        return (
            snapshot_download(repo, local_files_only=True)
            .replace("\\", "/")
            .split("/")[-1]
        )
    except Exception:  # noqa: BLE001
        return ""
