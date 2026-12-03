"""실험 코드를 새 콘솔 창(Python / R)에서 실행한다 — 사용자가 직접 보고 이어서 다뤄 볼 수 있게.

실험 폴더 아래 console_python / console_r 에 코드와 데이터 사본을 두고 새 창으로 띄운다.
- Python: `python -i` 로 실행 → 끝나면 >>> 프롬프트에서 model, df 등 변수를 그대로 쓸 수 있다. 그래프 창도 뜬다.
- R: R 콘솔에서 source(echo=TRUE) → 끝나면 > 프롬프트에 남는다. 그래프는 R 그래픽 창.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import runner
from .config import EXPERIMENTS_DIR
from .registry import SpecError, get_algorithm

_NEW_CONSOLE = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)

PY_LAUNCH = '''# 헤르메스 콘솔 실행기 -- 실험 코드를 실행한 뒤 이 창에서 변수(model, df, X_test ...)를 계속 다룰 수 있습니다.
import os

TITLE = {title_py}
os.system("title " + TITLE)
print("=" * 70)
print("  " + TITLE)
print("  폴더: " + os.getcwd())
print("=" * 70, flush=True)
try:
    # 이 창의 전역 변수로 직접 실행한다 -> 중간에 오류가 나도 그 전까지 만든 변수(df, model ...)가 남는다
    with open("experiment.py", encoding="utf-8") as _f:
        exec(compile(_f.read(), "experiment.py", "exec"), globals())
    print()
    print("-" * 70)
    print("  실행 완료. 아래 >>> 에서 변수(model, df, X_test, importance ...)를 바로 써 보세요.")
    print("  종료: exit()")
    print("-" * 70)
except SystemExit:
    pass
except BaseException:
    import traceback

    traceback.print_exc()
    print()
    print("  오류가 났습니다. 위 메시지를 확인하세요. 오류 전까지 만든 변수는 >>> 에서 쓸 수 있습니다. 종료: exit()")
'''

# R 실행기는 ASCII만 쓴다 (R 4.2 미만은 프로필을 CP949로 읽음) -- 한글은 \uXXXX로 바꿔 넣는다
R_LAUNCH = '''# Hermes console launcher: load the user's profile, then run experiment.R at startup
local({{
  p <- {user_profile}
  if (nzchar(p) && file.exists(p)) try(sys.source(p, envir = globalenv()))  # a failing profile must not stop the run
}})
.hermes_user_first <- get0(".First", envir = globalenv(), inherits = FALSE)
.First <- function() {{
  # .First runs before the default packages are attached, so attach them first
  for (p in getOption("defaultPackages")) suppressPackageStartupMessages(library(p, character.only = TRUE))
  if (is.function(.hermes_user_first)) try(.hermes_user_first())
  cat(strrep("=", 70), "\\n  ", {title_r}, "\\n  {folder_label}: ", getwd(), "\\n", strrep("=", 70), "\\n", sep = "")
  ok <- tryCatch({{ source("experiment.R", encoding = "UTF-8", echo = TRUE, max.deparse.length = Inf); TRUE }},
                 error = function(e) {{ message("\\n", "{error_label}: ", conditionMessage(e)); FALSE }})
  cat("\\n", strrep("-", 70), "\\n", if (ok) "{done_msg}\\n" else "{fail_msg}\\n",
      "  {quit_label}: q()\\n", strrep("-", 70), "\\n", sep = "")
}}
'''


def _r_str(text: str) -> str:
    # R 문자열 안에 넣을 ASCII 표현 (한글 -> \\uXXXX)
    out = []
    for ch in text:
        if ch == '"' or ch == "\\":
            out.append("\\" + ch)
        elif ord(ch) < 128:
            out.append(ch)
        else:
            out.append(f"\\u{ord(ch):04x}")
    return "".join(out)


def _title_safe(text: str) -> str:
    # 창 제목은 cmd의 title 명령으로 바꾸므로 특수문자(& | ^ < > " %)는 뺀다
    return re.sub(r'[&|^<>"%\r\n]', "", text)


def _clean_env() -> dict:
    """헤르메스 내부 실행용 변수는 빼고, 그래프 창이 뜨도록 한다."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_") and k not in ("MPLBACKEND", "R_PROFILE_USER")}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    return env


def _prepare(exp: dict, ds: dict, lang: str, name: str | None = None) -> Path:
    folder = EXPERIMENTS_DIR / f"exp_{exp['id']:05d}" / (name or f"console_{lang}")
    folder.mkdir(parents=True, exist_ok=True)
    src = Path(ds["path"])
    if not src.exists():
        raise SpecError("이 실험의 데이터 파일을 찾을 수 없습니다. 데이터를 다시 불러온 뒤 실행하세요.")
    name = "experiment.py" if lang == "python" else "experiment.R"
    try:
        shutil.copyfile(src, folder / ds["file_name"])  # 코드가 읽는 파일 이름 그대로
        (folder / name).write_text(exp["code_python"] if lang == "python" else exp["code_r"], encoding="utf-8")
    except OSError:
        raise SpecError(f"콘솔 폴더의 파일이 다른 프로그램(엑셀 등)에서 열려 있어 준비할 수 없습니다. 닫은 뒤 다시 누르세요: {folder}") from None
    return folder


def launch(exp: dict, ds: dict, lang: str) -> dict:
    if sys.platform != "win32":  # pragma: no cover
        raise SpecError("콘솔 실행은 Windows에서만 지원합니다.")
    if lang not in ("python", "r"):
        raise SpecError("lang은 python 또는 r 입니다.")
    code = exp["code_python"] if lang == "python" else exp["code_r"]
    if not code:
        raise SpecError("실행할 코드가 없습니다.")
    if lang == "r" and not get_algorithm(exp["algorithm_id"]).get("r_support", True):
        raise SpecError("이 모델은 Python 전용이라 R 코드가 없습니다.")
    title = _title_safe(f"Hermes 실험 #{exp['id']} - {exp['algorithm_id']} ({'Python' if lang == 'python' else 'R'})")
    user_profile = os.environ.get("R_PROFILE_USER") or ""  # 사용자가 지정한 R 프로필이 있으면 그것을 읽는다
    env = _clean_env()
    if lang == "python":
        folder = _prepare(exp, ds, lang)
        (folder / "run_console.py").write_text(PY_LAUNCH.format(title_py=json.dumps(title, ensure_ascii=False)), encoding="utf-8")
        cmd = [sys.executable, "-i", "run_console.py"]
    else:
        rscript = runner.find_rscript()
        if not rscript:
            raise SpecError("R이 설치되어 있지 않습니다. R을 설치한 뒤 다시 시도하세요 (https://cran.r-project.org).")
        bin_dir = Path(rscript).parent
        rterm = next((p for p in (bin_dir / "x64" / "Rterm.exe", bin_dir / "Rterm.exe", bin_dir / "R.exe") if p.exists()), None)
        if rterm is None:
            raise SpecError("R 콘솔(Rterm.exe)을 찾을 수 없습니다.")
        folder = _prepare(exp, ds, lang)
        profile = f'"{_r_str(user_profile)}"' if user_profile else 'path.expand("~/.Rprofile")'
        (folder / "run_console.R").write_text(R_LAUNCH.format(
            user_profile=profile, title_r=f'"{_r_str(title)}"', folder_label=_r_str("폴더"), error_label=_r_str("오류"),
            done_msg=_r_str("  실행 완료. 아래 > 에서 변수(model, df, test ...)를 바로 써 보세요."),
            fail_msg=_r_str("  오류가 났습니다. 위 메시지를 확인하세요. 오류 전까지 만든 변수는 > 에서 쓸 수 있습니다."),
            quit_label=_r_str("종료")), encoding="ascii")
        env["R_PROFILE_USER"] = str(folder / "run_console.R")
        cmd = [str(rterm), "--no-save", "--no-restore"]
    subprocess.Popen(cmd, cwd=folder, env=env, creationflags=_NEW_CONSOLE)  # noqa: S603 -- 앱이 만든 코드·고정 실행 파일
    return {"folder": str(folder), "lang": lang}


# ------------------------------------------------------------------ RStudio
RPROJ = """Version: 1.0

RestoreWorkspace: No
SaveWorkspace: No
AlwaysSaveHistory: No

EnableCodeIndexing: Yes
Encoding: UTF-8

AutoAppendNewline: Yes
"""

# 프로젝트 .Rprofile (ASCII): 사용자 프로필을 읽고, RStudio가 뜨면 experiment.R을 편집기에 연다
RSTUDIO_PROFILE = """# Hermes: load the user's profile, then open experiment.R in the RStudio editor
local({
  p <- {user_profile}
  if (nzchar(p) && file.exists(p) && normalizePath(p) != normalizePath(".Rprofile", mustWork = FALSE))
    try(sys.source(p, envir = globalenv()))
})
setHook("rstudio.sessionInit", function(newSession) {
  f <- file.path(getwd(), "experiment.R")
  if (requireNamespace("rstudioapi", quietly = TRUE)) try(rstudioapi::navigateToFile(f))
  else if (exists(".rs.api.navigateToFile")) try(get(".rs.api.navigateToFile")(f))
}, action = "append")
"""  # {user_profile}은 _rstudio_profile에서 채운다


def _rstudio_profile(user_profile: str) -> str:
    lit = f'"{_r_str(user_profile)}"' if user_profile else 'path.expand("~/.Rprofile")'
    return RSTUDIO_PROFILE.replace("{user_profile}", lit)


def find_rstudio() -> str | None:
    if p := shutil.which("rstudio"):
        return p
    bases = [os.environ.get(k, "") for k in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA")]
    for base in filter(None, bases):
        for sub in ("RStudio", r"Posit\RStudio", r"Programs\RStudio", r"RStudio\bin"):  # bin: 2022년 이전 설치
            cand = Path(base) / sub / "rstudio.exe"
            if cand.exists():
                return str(cand)
    try:
        import winreg

        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\rstudio.exe") as k:
                    v = os.path.expandvars(winreg.QueryValue(k, None) or "").strip().strip('"')
                    if v and Path(v).exists():
                        return v
            except OSError:
                continue
    except ImportError:  # pragma: no cover
        pass
    return None


def open_rstudio(exp: dict, ds: dict) -> dict:
    """실험 폴더(console_r)를 RStudio 프로젝트로 열고 experiment.R을 편집기에 띄운다 (작업 폴더 = 데이터가 있는 폴더)."""
    if not exp.get("code_r") or not get_algorithm(exp["algorithm_id"]).get("r_support", True):
        raise SpecError("이 모델은 Python 전용이라 R 코드가 없습니다.")
    rstudio = find_rstudio()
    if not rstudio:
        raise SpecError("RStudio를 찾을 수 없습니다. RStudio를 설치한 뒤 다시 시도하세요 (https://posit.co/download/rstudio-desktop/).")
    folder = EXPERIMENTS_DIR / f"exp_{exp['id']:05d}" / f"hermes_exp{exp['id']}_R"  # RStudio 창 제목 = 폴더 이름
    script = folder / "experiment.R"
    kept = False
    if script.exists():  # RStudio에서 고친 코드는 덮어쓰지 않는다
        try:
            kept = script.read_text(encoding="utf-8") != exp["code_r"]
        except (OSError, UnicodeDecodeError):
            kept = True
    if kept:
        script.rename(backup := folder / "experiment_edited.R.tmp")
    try:
        _prepare(exp, ds, "r", folder.name)
    finally:
        if kept:
            backup.replace(script)
    proj = folder / f"hermes_exp{exp['id']}.Rproj"
    if not proj.exists():
        proj.write_text(RPROJ, encoding="ascii")
    user_profile = os.environ.get("R_PROFILE_USER") or ""  # 사용자가 지정한 R 프로필이 있으면 그것을 읽는다
    (folder / ".Rprofile").write_text(_rstudio_profile(user_profile), encoding="ascii")
    subprocess.Popen([rstudio, str(proj)], cwd=folder, env=_clean_env())  # noqa: S603 -- 찾은 RStudio 실행 파일 + 앱이 만든 프로젝트
    return {"folder": str(folder), "project": str(proj), "kept_edits": kept}
