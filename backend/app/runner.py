"""생성 코드 실행기. 실험마다 별도 폴더 + 자식 프로세스로 격리해 실행한다.

범위: 제한 시간 + 낮은 CPU 우선순위 + 창 숨김 + 진행 표시(생성 코드의 "[진행 NN%] 단계" 줄을 실시간으로 읽음).
(Job Object 메모리 상한은 기획서 11.6에 따라 다음 단계에서 추가)
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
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
_session: dict = {"active": False, "cancelled": False}  # 여러 단계 실행(자동 탐색 → 최종 실험)
_lock = threading.Lock()


def cancel() -> bool:
    """실행 중인 실험 프로세스를 종료한다. 실행 중인 것이 없으면 False."""
    with _lock:
        if _session["active"]:
            _session["cancelled"] = True
        proc = _current["proc"]
        if proc is None or proc.poll() is not None:
            return _session["active"]  # 단계 사이: 다음 단계를 시작하지 않는다
        _current["cancelled"] = True
        proc.kill()
        return True


def busy() -> bool:
    """실험(Python 또는 R)이 실행 중인지."""
    with _lock:
        return _session["active"] or (_current["proc"] is not None and _current["proc"].poll() is None)


@contextmanager
def session():
    """여러 단계를 하나의 실행으로 묶는다. 이 동안 busy()는 참이고, 중지는 남은 단계에도 적용된다."""
    with _lock:
        _session.update(active=True, cancelled=False)
    try:
        yield
    finally:
        with _lock:
            _session.update(active=False, cancelled=False)


class Busy(Exception):
    pass


@contextmanager
def exclusive():
    """다른 실행이 없을 때만 시작한다 (확인과 점유를 한 번에). 실행 중이면 Busy."""
    with _lock:
        if _session["active"] or (_current["proc"] is not None and _current["proc"].poll() is None):
            raise Busy
        _session.update(active=True, cancelled=False)
    try:
        yield
    finally:
        with _lock:
            _session.update(active=False, cancelled=False)


def session_cancelled() -> bool:
    with _lock:
        return _session["cancelled"]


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


PROGRESS_RE = re.compile(r"^\[진행 (\d{1,3})%\]\s*(.+)$")


def progress() -> dict:
    """실행 중인 실험의 진행 상태 (생성 코드가 출력하는 '[진행 NN%] 단계' 줄 기준)."""
    with _lock:
        proc, p = _current["proc"], _current.get("progress")
        if proc is None or proc.poll() is not None or not p:
            return {"running": False}
        return {"running": True, "kind": p["kind"], "pct": p["pct"], "step": p["step"],
                "elapsed_sec": round(time.perf_counter() - p["t0"], 1)}


def _pump(stream, sink: list[str], on_line=None) -> None:
    for line in iter(stream.readline, ""):
        sink.append(line)
        if on_line:
            on_line(line)
    stream.close()


def _on_line(line: str) -> None:
    m = PROGRESS_RE.match(line.strip())
    if m:
        with _lock:
            if _current.get("progress"):
                _current["progress"].update(pct=min(int(m.group(1)), 99), step=m.group(2).strip())


def _run(cmd: list[str], workdir: Path, env: dict, result_path: Path) -> RunResult:
    """자식 프로세스로 실행하고 result.json을 읽는다. 실행 중지(cancel)·제한 시간·진행 표시를 공통 처리."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, cwd=workdir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", creationflags=_WIN_FLAGS,
    )
    kind = "r" if cmd[-1].endswith(".R") else "python"
    with _lock:
        _current.update(proc=proc, cancelled=False,
                        progress={"kind": kind, "pct": 2, "step": "라이브러리 불러오는 중", "t0": t0})
    out: list[str] = []
    err: list[str] = []
    readers = [threading.Thread(target=_pump, args=(proc.stdout, out, _on_line), daemon=True),
               threading.Thread(target=_pump, args=(proc.stderr, err), daemon=True)]
    for t in readers:
        t.start()
    timed_out = False
    try:
        proc.wait(timeout=RUN_TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        timed_out = True
    finally:
        for t in readers:
            t.join(timeout=5)
        with _lock:
            cancelled = _current["cancelled"]
            _current.update(proc=None, cancelled=False, progress=None)
    stdout, stderr = "".join(out), "".join(err)
    if timed_out and not cancelled:
        return RunResult(False, None, stdout, stderr, time.perf_counter() - t0,
                         f"제한 시간({RUN_TIMEOUT_SEC}초)을 넘어 실행을 중지했습니다.")
    dt = time.perf_counter() - t0
    if cancelled:
        return RunResult(False, None, stdout, stderr, dt, "사용자가 실행을 중지했습니다.", cancelled=True)
    (workdir / "run.log").write_text(stdout + "\n--- stderr ---\n" + stderr, encoding="utf-8")
    if proc.returncode != 0 or not result_path.exists():
        return RunResult(False, None, stdout, stderr, dt, _clean_error(stderr))
    result = _finite(json.loads(result_path.read_text(encoding="utf-8")))
    return RunResult(True, result, stdout, stderr, dt)


def run_python(code: str, workdir: Path, data_path: Path, data_name: str) -> RunResult:
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "experiment.py").write_text(code, encoding="utf-8")
    shutil.copyfile(data_path, workdir / data_name)
    result_path = workdir / "result.json"
    env = {**os.environ, "HERMES_RESULT": str(result_path), "PYTHONUTF8": "1",
           "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    return _run([sys.executable, "experiment.py"], workdir, env, result_path)


def _r_error(stderr: str) -> str:
    """R 오류를 사용자가 바로 고칠 수 있는 안내로."""
    m = re.search(r"there is no package called [‘'\"]([^’'\"]+)", stderr)
    if m:
        return f"R 패키지 '{m.group(1)}'가 설치되어 있지 않습니다. R에서 install.packages(\"{m.group(1)}\")를 실행하세요."
    lines = [ln.strip() for ln in stderr.strip().splitlines() if ln.strip() and not ln.startswith("Execution halted")]
    err = next((i for i, ln in enumerate(lines) if ln.startswith(("Error", "오류"))), None)
    return " ".join(lines[err:err + 2]) if err is not None else (lines[-1] if lines else "알 수 없는 오류")


def run_r(code: str, workdir: Path, data_path: Path, data_name: str, test_rows: Path | None,
          cv_folds: Path | None = None) -> RunResult:
    """생성된 R 코드를 Rscript로 실행. test_rows·cv_folds가 있으면 Python과 같은 테스트 행·교차검증 조각을 쓴다."""
    rscript = find_rscript()
    if not rscript:
        return RunResult(False, None, "", "", 0.0,
                         "R이 설치되어 있지 않습니다. https://cran.r-project.org 에서 R을 설치한 뒤 다시 시도하세요.")
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "experiment.R").write_text(code, encoding="utf-8")
    shutil.copyfile(data_path, workdir / data_name)
    result_path = workdir / "result.json"
    result_path.unlink(missing_ok=True)
    env = {**os.environ, "HERMES_RESULT": str(result_path), "R_DEFAULT_DEVICE": "pdf"}
    env.pop("HERMES_TEST_ROWS", None)
    env.pop("HERMES_CV_FOLDS", None)
    if test_rows and test_rows.exists():
        env["HERMES_TEST_ROWS"] = str(test_rows)
    if cv_folds and cv_folds.exists():
        env["HERMES_CV_FOLDS"] = str(cv_folds)
    run = _run([rscript, "experiment.R"], workdir, env, result_path)
    if not run.ok and not run.cancelled and run.stderr:
        run.error = _r_error(run.stderr)
    (workdir / "Rplots.pdf").unlink(missing_ok=True)
    return run
