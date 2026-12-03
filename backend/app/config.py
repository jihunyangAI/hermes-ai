"""경로와 실행 설정. 환경 변수로 덮어쓸 수 있다."""

import os
import shutil
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_DIR = ROOT / "registry"
TEMPLATES_DIR = ROOT / "templates"
EXAMPLES_DIR = ROOT / "examples"
FRONTEND_DIST = ROOT / "frontend" / "dist"


def _base_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share"))


def _default_data_dir() -> Path:
    # 'Hermes'는 같은 이름의 다른 프로그램(AI 에이전트)도 쓰는 폴더라 전용 이름을 쓴다
    return _base_dir() / "HermesAI"


# 이전 버전이 데이터를 두던 폴더에서 헤르메스 AI의 것만 옮긴다 (그 폴더의 다른 프로그램 파일은 건드리지 않음)
LEGACY_ITEMS = ("hermes.db", "settings.json", "datasets", "experiments", "assistant")


def _same(a: Path, b: Path) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def migrate_legacy(new: Path, legacy: Path) -> Path:
    """legacy에 헤르메스 DB가 있고 new에 없으면 옮긴다. 옮길 수 없으면(DB 사용 중 등) 이번 실행은 legacy를 그대로 쓴다."""
    if (new / "hermes.db").exists() or not (legacy / "hermes.db").exists() or _same(new, legacy):
        return new
    try:
        new.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy / "hermes.db"), str(new / "hermes.db"))  # DB부터: 실패하면 아무것도 옮기지 않은 상태
    except OSError:
        return legacy
    for name in LEGACY_ITEMS[1:]:
        src, dst = legacy / name, new / name
        if src.exists() and not dst.exists():
            try:
                shutil.move(str(src), str(dst))
            except OSError:
                pass
    # 업로드한 데이터의 저장 경로(절대경로)를 새 폴더 기준으로
    old_prefix, new_prefix = str(legacy / "datasets"), str(new / "datasets")
    con = sqlite3.connect(new / "hermes.db")
    try:
        with con:
            con.execute("UPDATE datasets SET path = ? || substr(path, ?) WHERE path LIKE ? || '%'",
                        (new_prefix, len(old_prefix) + 1, old_prefix))
    except sqlite3.Error:
        pass
    finally:
        con.close()
    _copy_claude_sessions(legacy / "assistant", new / "assistant")
    return new


def _claude_project_dir(cwd: Path) -> Path:
    # Claude Code는 대화 세션을 작업 폴더 경로별(영숫자 외 문자는 '-')로 ~/.claude/projects에 둔다
    enc = "".join(ch if ch.isascii() and ch.isalnum() else "-" for ch in str(cwd))
    return Path.home() / ".claude" / "projects" / enc


def _copy_claude_sessions(old_cwd: Path, new_cwd: Path) -> None:
    """작업 폴더가 바뀌어도 이전 대화를 이어갈 수 있게 세션 기록을 복사한다 (원본은 그대로 둔다)."""
    src, dst = _claude_project_dir(old_cwd), _claude_project_dir(new_cwd)
    if src.is_dir() and not dst.exists():
        try:
            shutil.copytree(src, dst)
        except OSError:
            pass


_env_dir = os.environ.get("HERMES_DATA_DIR")
DATA_DIR = Path(_env_dir) if _env_dir else _default_data_dir()
if _same(DATA_DIR, _default_data_dir()):  # 기본 위치를 쓸 때만 (테스트처럼 다른 폴더를 지정하면 이전하지 않음)
    DATA_DIR = migrate_legacy(DATA_DIR, _base_dir() / "Hermes")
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
