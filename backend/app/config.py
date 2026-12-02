"""경로와 실행 설정. 환경 변수로 덮어쓸 수 있다."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DIR = ROOT / "registry"
TEMPLATES_DIR = ROOT / "templates"
EXAMPLES_DIR = ROOT / "examples"
FRONTEND_DIST = ROOT / "frontend" / "dist"


def _default_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "Hermes"


DATA_DIR = Path(os.environ.get("HERMES_DATA_DIR") or _default_data_dir())
DATASETS_DIR = DATA_DIR / "datasets"
EXPERIMENTS_DIR = DATA_DIR / "experiments"
DB_PATH = DATA_DIR / "hermes.db"

# 실행한 소스 저장 위치: <SOURCE_ROOT>/python/날짜/, <SOURCE_ROOT>/R/날짜/
SOURCE_ROOT = Path(os.environ.get("HERMES_SOURCE_DIR") or ROOT)
PY_SOURCE_DIR = SOURCE_ROOT / "python"
R_SOURCE_DIR = SOURCE_ROOT / "R"

RUN_TIMEOUT_SEC = int(os.environ.get("HERMES_RUN_TIMEOUT", "600"))
MAX_UPLOAD_MB = int(os.environ.get("HERMES_MAX_UPLOAD_MB", "200"))

for d in (DATASETS_DIR, EXPERIMENTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
