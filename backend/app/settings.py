"""사용자 설정 (%LOCALAPPDATA%\\HermesAI\\settings.json). 설치본·start.bat이 같은 파일을 쓴다."""

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

from .config import DATA_DIR, SOURCE_ROOT
from .registry import SpecError

SETTINGS_PATH = DATA_DIR / "settings.json"
DEFAULTS = {"source_dir": None, "save_csv": True,
            "assistant_provider": "claude", "assistant_model": None}  # 헤르메스 대화 AI (None = 제공자 기본 모델)


def load() -> dict:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    return {**DEFAULTS, **{k: v for k, v in data.items() if k in DEFAULTS}}


def source_root() -> Path:
    """실행 소스를 저장할 최상위 폴더. 그 아래에 python\\날짜, R\\날짜가 생긴다."""
    custom = load()["source_dir"]
    return Path(custom) if custom else SOURCE_ROOT


def describe() -> dict:
    s = load()
    return {**s, "default_source_dir": str(SOURCE_ROOT), "effective_source_dir": str(source_root())}


def _check_writable(folder: Path) -> None:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / f".hermes_write_test_{uuid.uuid4().hex[:8]}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as e:
        raise SpecError(f"이 폴더에 저장할 수 없습니다: {folder} ({e.strerror or e})") from None


_PICKER = r"""
import sys, tkinter
from tkinter import filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)  # 앱 창 뒤에 숨지 않도록
root.update()
path = filedialog.askdirectory(parent=root, initialdir=sys.argv[1] or None,
                               title="실행 소스를 저장할 폴더를 고르세요", mustexist=False)
root.destroy()
sys.stdout.write(path or "")
"""


def pick_folder(initial: str | None = None) -> str | None:
    """Windows 폴더 선택 창을 띄워 고른 경로를 돌려준다 (취소하면 None).
    Tk는 스레드에 민감하므로 엔진과 분리된 별도 프로세스에서 연다."""
    start = initial or str(source_root())
    if not Path(start).is_dir():
        start = str(Path.home())
    try:
        out = subprocess.run(
            [sys.executable, "-c", _PICKER, start],
            capture_output=True, text=True, encoding="utf-8", timeout=600,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.TimeoutExpired:
        return None
    if out.returncode != 0:
        raise SpecError("폴더 선택 창을 열 수 없습니다. 경로를 직접 입력하세요.")
    path = out.stdout.strip()
    return str(Path(path)) if path else None


def update(payload: dict) -> dict:
    s = load()
    if "source_dir" in payload:
        raw = (payload.get("source_dir") or "").strip().strip('"')
        if not raw:
            s["source_dir"] = None  # 기본 위치로
        else:
            folder = Path(os.path.expandvars(os.path.expanduser(raw)))
            if not folder.is_absolute():
                raise SpecError("전체 경로를 입력하세요. 예: D:\\분석\\Hermes")
            _check_writable(folder)
            s["source_dir"] = str(folder)
    if "save_csv" in payload:
        s["save_csv"] = bool(payload["save_csv"])
    if "assistant_provider" in payload:  # 값 검증은 assistant.select에서
        s["assistant_provider"] = str(payload["assistant_provider"])
        s["assistant_model"] = payload.get("assistant_model")
    SETTINGS_PATH.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    return describe()
