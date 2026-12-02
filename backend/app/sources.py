"""실행한 실험의 소스를 프로젝트의 python/, R/ 폴더에 날짜별로 저장한다.

python/2026-12-03/random_forest_titanic.py
R/2026-12-03/random_forest_titanic.R
같은 날 같은 알고리즘·데이터로 다시 실행하면 _2, _3 … 을 붙여 덮어쓰지 않는다.
소스가 읽는 데이터 CSV도 같은 날짜 폴더에 넣어, 그 폴더에서 바로 실행할 수 있게 한다.
"""

import filecmp
import re
import shutil
from datetime import date
from pathlib import Path

from . import settings

_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f\s]+')


def _safe(name: str) -> str:
    return _ILLEGAL.sub("_", name).strip("._") or "data"


def data_name(dataset: dict) -> str:
    if dataset.get("example_id"):
        return dataset["example_id"]
    return _safe(Path(dataset["name"]).stem)


def _place_data(folder: Path, file_name: str, data_path: Path) -> str:
    """날짜 폴더에 CSV를 넣고, 실제로 쓴 파일 이름을 돌려준다.
    같은 이름의 다른 데이터가 이미 있으면 (예: 업로드 파일들이 모두 data.csv) 이름 뒤에 _2, _3 …을 붙인다."""
    stem, suffix = Path(file_name).stem, Path(file_name).suffix or ".csv"
    name, n = file_name, 1
    while (folder / name).exists():
        if filecmp.cmp(folder / name, data_path, shallow=False):
            return name  # 같은 데이터가 이미 있음
        n += 1
        name = f"{stem}_{n}{suffix}"
    shutil.copyfile(data_path, folder / name)
    return name


def save(algo_id: str, dataset: dict, code: dict, data_path: Path | None = None) -> dict:
    day = date.today().isoformat()
    root = settings.source_root()  # 설정 화면에서 바꾼 폴더 (기본: 프로젝트 폴더 또는 문서\Hermes)
    py_dir, r_dir = root / "python" / day, root / "R" / day
    py_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)
    base = f"{algo_id}_{data_name(dataset)}"
    stem, n = base, 1
    while (py_dir / f"{stem}.py").exists() or (r_dir / f"{stem}.R").exists():
        n += 1
        stem = f"{base}_{n}"
    py_path, r_path = py_dir / f"{stem}.py", r_dir / f"{stem}.R"
    py_code, r_code = code["python"], code["r"]
    out = {"python": str(py_path), "r": str(r_path)}
    if data_path and data_path.exists() and settings.load()["save_csv"]:
        orig = dataset["file_name"]
        py_name = _place_data(py_dir, orig, data_path)
        r_name = _place_data(r_dir, orig, data_path)
        # 이름이 바뀐 경우에만 소스 안의 파일 이름도 바꾼다 (헤더 주석·로드 줄)
        py_code = py_code.replace(orig, py_name) if py_name != orig else py_code
        r_code = r_code.replace(orig, r_name) if r_name != orig else r_code
        out["data_python"], out["data_r"] = str(py_dir / py_name), str(r_dir / r_name)
    py_path.write_text(py_code, encoding="utf-8")
    r_path.write_text(r_code, encoding="utf-8")
    return out
