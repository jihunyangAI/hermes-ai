"""학습된 모델 내보내기(zip)와 새 데이터 예측.

모델 파일은 실험 실행 때 생성 코드가 실험 폴더에 model.joblib로 남긴다 (Python ml/glm 템플릿).
예측은 엔진 안에서 모델을 풀지 않고 자식 프로세스(predict_script.py)로 실행한다 — 시간 제한·중지 공통 처리.
"""

import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from datetime import date, datetime
from pathlib import Path

from . import runner, settings, sources
from .config import EXPERIMENTS_DIR
from .registry import SpecError

SCRIPT = Path(__file__).with_name("predict_script.py")


def exp_dir(exp_id: int) -> Path:
    return EXPERIMENTS_DIR / f"exp_{exp_id:05d}"


def model_path(exp_id: int) -> Path:
    return exp_dir(exp_id) / "model.joblib"


def has_model(exp_id: int) -> bool:
    return model_path(exp_id).exists()


def _require(exp: dict) -> Path:
    p = model_path(exp["id"])
    if not p.exists():
        raise SpecError("이 실험에는 저장된 모델이 없습니다. 모델 저장 기능을 추가하기 전에 실행했거나 통계 검정(t-검정·ANOVA 등)입니다. "
                        "같은 설정으로 다시 실행하면 모델이 저장됩니다.")
    return p


def _safe(name: str, limit: int = 50) -> str:
    # 쉼표는 탐색기 /select 인자를 끊으므로 함께 바꾼다
    return re.sub(r'[\\/:*?"<>|,;\s]+', "_", name).strip("_")[:limit] or "data"


def _unique(folder: Path, stem: str, ext: str) -> Path:
    p, n = folder / f"{stem}{ext}", 1
    while p.exists():
        n += 1
        p = folder / f"{stem}_{n}{ext}"
    return p


def _readme(exp: dict, ds: dict | None) -> str:
    res = exp.get("result") or {}
    m = ", ".join(f"{k}={v:.4f}" for k, v in (res.get("metrics") or {}).items() if isinstance(v, (int, float)))
    vers = ", ".join(f"{k} {v}" for k, v in (res.get("versions") or {}).items())
    return f"""헤르메스 모델 — 실험 #{exp['id']} ({exp['algorithm_id']})
========================================
데이터   : {(ds or {}).get('name') or exp['dataset_id']}
타겟     : {exp['target']}  ({'분류' if exp['task'] == 'classification' else '회귀'})
피처     : {', '.join(exp['features'] or [])}
테스트 성능: {m}
학습 환경 : {vers}
만든 시각 : {datetime.now().strftime('%Y-%m-%d %H:%M')}

[새 데이터로 예측하기]
  1) 위 피처 열이 들어 있는 CSV를 준비합니다 (열 이름이 같아야 합니다. 타겟 열은 없어도 됩니다).
  2) 이 폴더에서:  python predict.py model.joblib 새데이터.csv
  3) 새데이터_예측.csv 가 생깁니다 (원래 열 + 예측_{exp['target']}{' + 클래스별 확률' if exp['task'] == 'classification' else ''}).

[코드에서 직접 쓰기]
  import joblib
  bundle = joblib.load("model.joblib")   # dict: model, features, target, classes ...
  # bundle["model"]은 학습 데이터 80%로 학습한 모델입니다 (전처리 포함).
  # 심층 신경망(PyTorch) 모델은 불러오기 전에 같은 클래스가 있어야 합니다: from predict import HermesTorchNet
  #   (predict.py가 있는 폴더에서, torch 설치 필요) 후 __main__에 등록 — 가장 쉬운 방법은 predict.py로 예측하는 것입니다.
  # TabNet 모델도 같은 방식: from predict import HermesTabNet (torch·pytorch-tabnet 설치 필요)

주의: 모델 파일은 pickle 형식이라 믿을 수 있는 파일만 여세요. 학습 때와 같은 버전의 패키지에서 여는 것이 안전합니다.
{_DATA_NOTE if exp['algorithm_id'] in DATA_INSIDE else ''}"""


DATA_INSIDE = {"knn", "svm"}
_DATA_NOTE = ("주의: 이 모델(KNN·SVM)은 예측할 때 학습 데이터의 행을 직접 쓰므로, 모델 파일 안에 학습 데이터 일부(표준화된 값)가 들어 있습니다. "
              "다른 사람과 공유할 때 유의하세요.\n")


def export(exp: dict, ds: dict | None) -> str:
    """모델 + predict.py + 설명서를 zip으로 묶어 소스 폴더\\models\\날짜에 저장. 경로 반환."""
    src = _require(exp)
    folder = settings.source_root() / "models" / date.today().isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    data = sources.data_name(ds) if ds else exp["dataset_id"]
    out = _unique(folder, f"{_safe(exp['algorithm_id'] + '_' + data)}_exp{exp['id']}", ".zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(src, "model.joblib")
        z.write(SCRIPT, "predict.py")
        z.writestr("README.txt", _readme(exp, ds).encode("utf-8-sig"))
        z.writestr("model_info.json", json.dumps({
            "experiment": exp["id"], "algorithm_id": exp["algorithm_id"], "task": exp["task"], "target": exp["target"],
            "features": exp["features"], "metrics": (exp.get("result") or {}).get("metrics"),
            "versions": (exp.get("result") or {}).get("versions")}, ensure_ascii=False, indent=2))
    return str(out)


def predict(exp: dict, csv_path: Path, file_name: str, encoding: str, sep: str) -> dict:
    """새 CSV로 예측 → 결과 CSV를 소스 폴더\\predictions\\날짜에 저장하고 미리보기·요약 반환."""
    src = _require(exp)
    work = Path(tempfile.mkdtemp(prefix="predict_", dir=exp_dir(exp["id"])))
    try:  # 새 데이터 사본(입력·미리보기·로그)은 성공·실패와 관계없이 남기지 않는다
        shutil.copyfile(SCRIPT, work / "predict.py")
        shutil.copyfile(csv_path, work / "input.csv")
        result_path = work / "result.json"
        env = {**os.environ, "HERMES_RESULT": str(result_path), "HERMES_ENCODING": encoding, "HERMES_SEP": sep,
               "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
        run = runner._run([sys.executable, "predict.py", str(src), "input.csv", "output.csv"], work, env, result_path)
        if run.cancelled:
            raise SpecError("예측을 중지했습니다.")
        if not run.ok:
            msg = re.sub(r"^\w+(Error|Exception): ", "", run.error or "알 수 없는 오류")
            raise SpecError(f"예측 실패: {msg}")
        folder = settings.source_root() / "predictions" / date.today().isoformat()
        folder.mkdir(parents=True, exist_ok=True)
        out = _unique(folder, f"{_safe(Path(file_name).stem)}_예측_exp{exp['id']}", ".csv")
        shutil.move(str(work / "output.csv"), out)
        return {**run.result, "path": str(out), "file_name": file_name, "runtime_sec": round(run.runtime_sec, 2),
                "data_inside": exp["algorithm_id"] in DATA_INSIDE}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def open_folder(path: str) -> None:
    """저장한 파일을 탐색기에서 보여 준다 (헤르메스가 저장하는 폴더 안만 허용)."""
    root = settings.source_root().resolve()
    lexical = os.path.normcase(os.path.abspath(path))
    # 먼저 글자만으로 확인한다 (네트워크 경로 등은 파일 시스템에 묻기 전에 거부)
    if not lexical.startswith(os.path.normcase(str(root)) + os.sep):
        raise SpecError("열 수 없는 경로입니다.")
    p = Path(lexical).resolve()
    if root not in p.parents or not p.exists():
        raise SpecError("열 수 없는 경로입니다.")
    if sys.platform == "win32":
        import subprocess

        target = ["explorer", f"/select,{p}"] if p.is_file() else ["explorer", str(p)]
        subprocess.Popen(target)  # noqa: S603 -- 경로는 위에서 헤르메스 폴더 안으로 제한
    else:  # pragma: no cover
        raise SpecError("이 운영체제에서는 폴더 열기를 지원하지 않습니다.")
