"""프로젝트 공통 설정.

이 프로젝트는 짧은 MVP/프로토타입이므로 Notebook과 src 모듈에서
반복 사용하는 경로와 상수만 이 파일에서 관리합니다.
"""

from pathlib import Path


def find_project_root(start_path: Path | None = None) -> Path:
    """상위 디렉터리를 탐색해 pyproject.toml이 있는 프로젝트 root를 찾습니다."""
    current = (start_path or Path.cwd()).resolve()

    while not (current / "pyproject.toml").exists():
        if current.parent == current:
            raise FileNotFoundError(
                "pyproject.toml을 기준으로 프로젝트 root를 찾을 수 없습니다."
            )
        current = current.parent

    return current


PROJECT_ROOT = find_project_root()

DATA_ROOT = PROJECT_ROOT / "data"
RAW_ROOT = DATA_ROOT / "raw"
PREDIST_RAW_ROOT = RAW_ROOT / "predist_dataset"
INTERIM_ROOT = DATA_ROOT / "interim"
PROCESSED_ROOT = DATA_ROOT / "processed"

OUTPUT_ROOT = PROJECT_ROOT / "outputs"
MODEL_ROOT = OUTPUT_ROOT / "models"
FIGURE_ROOT = OUTPUT_ROOT / "figures"
REPORT_ROOT = OUTPUT_ROOT / "reports"

DOCS_ROOT = PROJECT_ROOT / "docs"

RANDOM_SEED = 42

DEFAULT_CHUNKSIZE = 100_000
DEFAULT_SAMPLE_ROWS = 10_000
PROFILE_CHUNKSIZE = 50_000
PROFILE_SAMPLE_ROWS = 2_000
HIGH_MISSING_RATE_THRESHOLD = 0.8
MIN_VALID_ROWS = 100

DEFAULT_WINDOW_SIZE_MINUTES = 60
DEFAULT_WINDOW_STRIDE_MINUTES = 10


def ensure_directories() -> None:
    """프로젝트에서 사용하는 기본 디렉터리가 없으면 생성합니다."""
    for path in [
        DATA_ROOT,
        RAW_ROOT,
        INTERIM_ROOT,
        PROCESSED_ROOT,
        OUTPUT_ROOT,
        MODEL_ROOT,
        FIGURE_ROOT,
        REPORT_ROOT,
        DOCS_ROOT,
    ]:
        path.mkdir(parents=True, exist_ok=True)
