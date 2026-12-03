"""선택 설치 구성요소 (지금은 PyTorch) — 헤르메스 전용 Python 환경에 필요할 때만 설치한다.

설치는 uv로 한다: 설치본은 앱 폴더의 bin/uv.exe, 개발 환경은 PATH의 uv.
`uv sync --inexact`(앱 시작 시)는 이렇게 추가한 패키지를 지우지 않는다.
"""

import importlib
import importlib.util
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from .registry import SpecError

COMPONENTS = {
    "torch": {
        "name": "PyTorch (CPU)",
        "size": "약 500MB",
        "packages": ["torch"],
        "index_url": "https://download.pytorch.org/whl/cpu",  # GPU 버전(수 GB) 대신 CPU 전용
    },
}

_lock = threading.Lock()
_jobs: dict[str, dict] = {}


def _uv() -> str | None:
    bundled = Path(__file__).resolve().parents[2] / "bin" / "uv.exe"  # 설치본: <앱>/backend/app → <앱>/bin/uv.exe
    if bundled.exists():
        return str(bundled)
    return shutil.which("uv")


def installed(cid: str) -> bool:
    importlib.invalidate_caches()
    return importlib.util.find_spec(cid) is not None


def version(cid: str) -> str | None:
    if not installed(cid):
        return None
    try:
        from importlib.metadata import version as v

        return v(cid)
    except Exception:  # noqa: BLE001 -- 버전을 못 읽어도 설치 여부는 맞다
        return "?"


def status() -> dict:
    out = {}
    with _lock:
        jobs = {k: dict(v) for k, v in _jobs.items()}
    for cid, c in COMPONENTS.items():
        job = jobs.get(cid, {})
        out[cid] = {"name": c["name"], "size": c["size"], "installed": installed(cid), "version": version(cid),
                    "installing": job.get("state") == "running", "error": job.get("error"), "log": job.get("log", "")[-1500:]}
    return out


def require(cids: list[str] | None) -> None:
    """알고리즘이 요구하는 구성요소가 없으면 안내와 함께 실행을 막는다."""
    for cid in cids or []:
        if cid in COMPONENTS and not installed(cid):
            c = COMPONENTS[cid]
            raise SpecError(f"이 모델은 {c['name']}이(가) 필요합니다. 모델 패널의 [{c['name']} 설치] 버튼으로 설치한 뒤 실행하세요 ({c['size']}).")


def _install(cid: str) -> None:
    c = COMPONENTS[cid]
    uv = _uv()
    log = ""
    try:
        if not uv:
            raise RuntimeError("설치 도구(uv)를 찾을 수 없습니다.")
        cmd = [uv, "pip", "install", "--python", sys.executable, *c["packages"], "--index-url", c["index_url"]]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for line in proc.stdout:  # type: ignore[union-attr]
            log += line
            with _lock:
                _jobs[cid]["log"] = log
        rc = proc.wait()
        if rc != 0 or not installed(cid):
            raise RuntimeError(f"설치에 실패했습니다 (코드 {rc}). 인터넷 연결을 확인하세요.")
        with _lock:
            _jobs[cid].update(state="done", error=None, finished=time.time())
    except Exception as e:  # noqa: BLE001 -- 사용자에게 사유를 보여 준다
        with _lock:
            _jobs[cid].update(state="error", error=str(e), log=log)


def start_install(cid: str) -> dict:
    if cid not in COMPONENTS:
        raise SpecError(f"알 수 없는 구성요소입니다: {cid}")
    with _lock:
        if _jobs.get(cid, {}).get("state") == "running":
            return {"started": False}
        if installed(cid):
            return {"started": False, "installed": True}
        _jobs[cid] = {"state": "running", "error": None, "log": "", "started": time.time()}
    threading.Thread(target=_install, args=(cid,), daemon=True).start()
    return {"started": True}
