"""생성 코드 실행기. 실험마다 별도 폴더 + 자식 프로세스로 격리해 실행한다.

MVP 범위: 제한 시간 + 낮은 CPU 우선순위 + 창 숨김.
(Job Object 메모리 상한은 기획서 11.6에 따라 다음 단계에서 추가)
"""

import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .config import RUN_TIMEOUT_SEC

_WIN_FLAGS = 0
if sys.platform == "win32":
    _WIN_FLAGS = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS


@dataclass
class RunResult:
    ok: bool
    result: dict | None
    stdout: str
    stderr: str
    runtime_sec: float
    error: str | None = None
    cancelled: bool = False


_current: dict = {"proc": None, "cancelled": False}
_lock = threading.Lock()


def cancel() -> bool:
    """실행 중인 실험 프로세스를 종료한다. 실행 중인 것이 없으면 False."""
    with _lock:
        proc = _current["proc"]
        if proc is None or proc.poll() is not None:
            return False
        _current["cancelled"] = True
        proc.kill()
        return True


def find_rscript() -> str | None:
    if p := shutil.which("Rscript"):
        return p
    if sys.platform == "win32":
        import winreg

        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(hive, r"SOFTWARE\R-core\R") as k:
                    exe = Path(winreg.QueryValueEx(k, "InstallPath")[0]) / "bin" / "Rscript.exe"
                    if exe.exists():
                        return str(exe)
            except OSError:
                continue
    return None


def _finite(v):
    """JSON 표준에 없는 inf/NaN(예: 단측검정 신뢰구간의 -inf)을 None으로 바꾼다."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_finite(x) for x in v]
    return v


def _clean_error(stderr: str) -> str:
    lines = [ln for ln in stderr.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else "알 수 없는 오류"


def run_python(code: str, workdir: Path, data_path: Path, data_name: str) -> RunResult:
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "experiment.py").write_text(code, encoding="utf-8")
    shutil.copyfile(data_path, workdir / data_name)
    result_path = workdir / "result.json"
    env = {**os.environ, "HERMES_RESULT": str(result_path), "PYTHONUTF8": "1",
           "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "experiment.py"], cwd=workdir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", creationflags=_WIN_FLAGS,
    )
    with _lock:
        _current.update(proc=proc, cancelled=False)
    try:
        stdout, stderr = proc.communicate(timeout=RUN_TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        return RunResult(False, None, stdout or "", stderr or "", time.perf_counter() - t0,
                         f"제한 시간({RUN_TIMEOUT_SEC}초)을 넘어 실행을 중지했습니다.")
    finally:
        with _lock:
            cancelled = _current["cancelled"]
            _current.update(proc=None, cancelled=False)
    dt = time.perf_counter() - t0
    if cancelled:
        return RunResult(False, None, stdout, stderr, dt, "사용자가 실행을 중지했습니다.", cancelled=True)
    (workdir / "run.log").write_text(stdout + "\n--- stderr ---\n" + stderr, encoding="utf-8")
    if proc.returncode != 0 or not result_path.exists():
        return RunResult(False, None, stdout, stderr, dt, _clean_error(stderr))
    result = _finite(json.loads(result_path.read_text(encoding="utf-8")))
    return RunResult(True, result, stdout, stderr, dt)
