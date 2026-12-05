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
    "prophet": {
        "name": "Prophet",
        "size": "약 60MB",
        "packages": ["prophet"],  # Stan 모형이 미리 컴파일되어 들어 있음 (cmdstanpy)
    },
    "pytorch_tabnet": {
        "name": "TabNet (PyTorch 필요)",
        "size": "약 1MB",
        "packages": ["pytorch-tabnet", "tqdm"],  # tqdm: TabNet이 쓰는 진행 표시 (--no-deps라 함께 받음)
        "no_deps": True,  # 의존성(torch 등)을 다시 받지 않음 — torch는 PyTorch 구성요소로 CPU 버전이 이미 설치됨
    },
}

_lock = threading.RLock()  # installed()가 잠금 안에서도 불리므로 재진입 가능해야 함
_jobs: dict[str, dict] = {}


def _uv() -> str | None:
    bundled = Path(__file__).resolve().parents[2] / "bin" / "uv.exe"  # 설치본: <앱>/backend/app → <앱>/bin/uv.exe
    if bundled.exists():
        return str(bundled)
    return shutil.which("uv")


INSTALL_TIMEOUT = 40 * 60  # 초. 이보다 오래 걸리면 멈추고 다시 시도할 수 있게 한다


def _running(cid: str) -> bool:
    with _lock:
        return _jobs.get(cid, {}).get("state") == "running"


def installed(cid: str) -> bool:
    """설치가 끝난 상태인지 (설치 중에는 폴더만 생겨도 아직 아님). 패키지 메타데이터까지 있어야 완료."""
    if _running(cid):
        return False
    importlib.invalidate_caches()
    if importlib.util.find_spec(cid) is None:
        return False
    try:
        from importlib.metadata import PackageNotFoundError, version as v

        v(cid)
        return True
    except PackageNotFoundError:
        return False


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
        cmd = [uv, "pip", "install", "--python", sys.executable, *c["packages"], *(["--index-url", c["index_url"]] if c.get("index_url") else []),
               *(["--no-deps"] if c.get("no_deps") else [])]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        timed_out = threading.Event()

        def _kill():
            timed_out.set()
            proc.kill()

        killer = threading.Timer(INSTALL_TIMEOUT, _kill)  # 멈춘 설치는 끊고 다시 시도할 수 있게
        killer.start()
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                log = (log + line)[-20000:]
                with _lock:
                    _jobs[cid]["log"] = log
            rc = proc.wait()
        finally:
            killer.cancel()
        with _lock:
            _jobs[cid]["state"] = "checking"
        if rc != 0:
            if timed_out.is_set():
                raise RuntimeError(f"설치가 {INSTALL_TIMEOUT // 60}분 넘게 끝나지 않아 중단했습니다. 인터넷 연결을 확인한 뒤 다시 시도하세요.")
            raise RuntimeError(f"설치에 실패했습니다 (코드 {rc}). 인터넷 연결을 확인하세요.")
        if not installed(cid):
            raise RuntimeError("설치 명령은 끝났지만 패키지를 불러올 수 없습니다. 헤르메스를 다시 시작한 뒤 확인하세요.")
        with _lock:
            _jobs[cid].update(state="done", error=None, finished=time.time())
    except Exception as e:  # noqa: BLE001 -- 사용자에게 사유를 보여 준다
        with _lock:
            _jobs[cid].update(state="error", error=str(e), log=log)


def start_install(cid: str) -> dict:
    if cid not in COMPONENTS:
        raise SpecError(f"알 수 없는 구성요소입니다: {cid}")
    with _lock:
        job = _jobs.get(cid, {})
        if job.get("state") == "running" and time.time() - job.get("started", 0) < INSTALL_TIMEOUT + 60:
            return {"started": False}
        if installed(cid):
            return {"started": False, "installed": True}
        _jobs[cid] = {"state": "running", "error": None, "log": "", "started": time.time()}
    threading.Thread(target=_install, args=(cid,), daemon=True).start()
    return {"started": True}
