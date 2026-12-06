"""데스크톱 앱이 비정상 종료돼도(강제 종료·설치 중 종료·충돌) 엔진이 남지 않게: 앱 프로세스가 끝나면 엔진과 그 자식까지 끝낸다.

앱(Hermes.exe)은 정상 종료 때 엔진 트리를 taskkill로 끝내지만, 앱이 강제로 끝나면 그 코드가 돌지 못해 엔진이 계속 남았다.
앱이 HERMES_PARENT_PID로 자기 프로세스 번호를 넘기면, 엔진은 그 프로세스가 끝나기를 기다렸다가 자기 트리를 끝낸다.
"""
import os
import subprocess
import sys
import threading

SYNCHRONIZE = 0x00100000
INFINITE = 0xFFFFFFFF


def _wait_for_exit(pid: int) -> bool:
    """pid 프로세스가 끝날 때까지 기다림 (Windows). 이미 없으면 바로 True, 권한 문제 등으로 열 수 없으면 False(감시 안 함)."""
    import ctypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    h = k32.OpenProcess(SYNCHRONIZE, False, pid)
    if not h:
        return ctypes.get_last_error() == 87  # ERROR_INVALID_PARAMETER = 그런 프로세스 없음 (이미 끝남)
    try:
        k32.WaitForSingleObject(ctypes.c_void_p(h), INFINITE)
        return True
    finally:
        k32.CloseHandle(ctypes.c_void_p(h))


def _shutdown() -> None:
    """엔진 자신과 자식(실험 실행·R·콘솔)을 함께 끝냄."""
    try:
        subprocess.run(["taskkill", "/PID", str(os.getpid()), "/T", "/F"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=30)
    finally:
        os._exit(0)


def watch(pid: int) -> threading.Thread | None:
    if sys.platform != "win32" or pid <= 0:
        return None

    def run():
        if _wait_for_exit(pid):
            _shutdown()

    t = threading.Thread(target=run, name="parent-watchdog", daemon=True)
    t.start()
    return t


def start_from_env() -> None:
    try:
        pid = int(os.environ.get("HERMES_PARENT_PID", "0"))
    except ValueError:
        return
    watch(pid)
