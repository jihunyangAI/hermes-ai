"""데이터셋 읽기(인코딩·구분자 자동 감지), 저장, 프로파일링, 문제 유형 판별."""

import codecs
import csv
import json
import re
import shutil
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import store
from .config import DATASETS_DIR, EXAMPLES_DIR
from .registry import SpecError

WIN_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
ENCODINGS = ["utf-8-sig", "cp949", "latin-1"]
ID_NAME = re.compile(r"(^id$|_id$|^id_|^index$|^unnamed)", re.I)
TARGET_HINT = re.compile(r"^(target|label|y|class|outcome|survived|price|species)$", re.I)


# ---------------------------------------------------------------- 읽기
def sniff(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()[:65536]
    for enc in ENCODINGS:
        try:
            text = codecs.getincrementaldecoder(enc)().decode(raw, final=False)  # 경계에서 잘린 문자 허용
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - latin-1은 항상 성공
        raise SpecError("파일 인코딩을 알 수 없습니다.")
    try:
        sep = csv.Sniffer().sniff(text.splitlines()[0] if text else ",", delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    return enc, sep


@lru_cache(maxsize=16)
def _read_cached(path: str, mtime: float, encoding: str, sep: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding=encoding, sep=sep)


def read_dataset(ds: dict) -> pd.DataFrame:
    p = Path(ds["path"])
    return _read_cached(str(p), p.stat().st_mtime, ds["encoding"], ds["sep"])


def _safe_file_name(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_")
    if not stem or stem.upper() in WIN_RESERVED:
        stem = f"data_{stem}" if stem else "data"
    return f"{stem}.csv"  # 한글 파일명은 R/Python 경로 문제를 피하기 위해 영문으로


def save_upload(src: Path, original_name: str) -> dict:
    enc, sep = sniff(src)
    try:
        df = pd.read_csv(src, encoding=enc, sep=sep)
    except Exception as e:  # noqa: BLE001
        raise SpecError(f"CSV를 읽을 수 없습니다: {e}") from None
    if df.shape[1] < 2:
        raise SpecError("열이 2개 이상 필요합니다. 구분자를 확인해 주세요.")
    if len(df) < 10:
        raise SpecError("행이 너무 적습니다 (최소 10행).")
    ds_id = uuid.uuid4().hex[:12]
    file_name = _safe_file_name(original_name)
    dest_dir = DATASETS_DIR / ds_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / file_name
    shutil.copyfile(src, dest)
    store.insert_dataset(
        id=ds_id, name=original_name, source="upload", file_name=file_name, path=str(dest),
        encoding=enc, sep=sep, n_rows=len(df), n_cols=df.shape[1],
    )
    return store.get_dataset(ds_id)


# ---------------------------------------------------------------- 예제
@lru_cache(maxsize=1)
def example_catalog() -> list[dict]:
    """예제 목록. 데이터 파일이 없는 예제는 뺀다 -- 재배포가 금지된 데이터(무비렌즈)는 저장소에 넣지 않고 각자 컴퓨터에만 둠 (local_only)."""
    cat = yaml.safe_load((EXAMPLES_DIR / "catalog.yaml").read_text(encoding="utf-8"))
    return [e for e in cat if not e.get("local_only") or (EXAMPLES_DIR / e["file"]).exists()]


def fix_example_paths() -> None:
    """예제 데이터는 앱과 함께 설치되므로, 기록된 경로를 현재 설치 위치로 맞춘다 (개발본·이전 설치 경로가 남아 있어도 동작)."""
    for ex in example_catalog():
        store.set_dataset_path(f"ex-{ex['id']}", str(EXAMPLES_DIR / ex["file"]))


def load_example(example_id: str) -> dict:
    ex = next((e for e in example_catalog() if e["id"] == example_id), None)
    if not ex:
        raise SpecError(f"알 수 없는 예제: {example_id}")
    ds_id = f"ex-{example_id}"
    path = EXAMPLES_DIR / ex["file"]
    if existing := store.get_dataset(ds_id):
        return existing
    df = pd.read_csv(path)
    store.insert_dataset(
        id=ds_id, name=ex["name"], source="example", file_name=ex["file"], path=str(path),
        encoding="utf-8", sep=",", n_rows=len(df), n_cols=df.shape[1], example_id=example_id,
    )
    return store.get_dataset(ds_id)


# ---------------------------------------------------------------- 프로파일
def column_kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "categorical"


def infer_task(s: pd.Series) -> str:
    s = s.dropna()
    if column_kind(s) == "numeric" and s.nunique() > 10:
        return "regression"
    return "classification"


def _to_py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v) if np.isfinite(v) else None
    return v


def profile(ds: dict) -> dict:
    from .explore import box_stats, parse_dates  # explore가 이 모듈을 쓰므로 함수 안에서 가져옴

    df = read_dataset(ds)
    n = len(df)
    columns = []
    for name in df.columns:
        s = df[name]
        kind = column_kind(s)
        nunique = int(s.nunique(dropna=True))
        col = {
            "name": str(name),
            "kind": kind,
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "unique": nunique,
            "id_like": bool(ID_NAME.search(str(name)) or (nunique == n and kind != "numeric" and n > 20)
                            or (kind == "numeric" and nunique == n and n > 20
                                and pd.api.types.is_integer_dtype(s) and s.is_monotonic_increasing)),
            "task": infer_task(s),
        }
        nonnull = s.dropna()
        if kind == "numeric":
            nonnull = nonnull[np.isfinite(nonnull.astype(float))]
        if kind == "numeric" and len(nonnull):
            col["stats"] = {k: _to_py(v) for k, v in {
                "mean": nonnull.mean(), "std": nonnull.std(), "min": nonnull.min(),
                "median": nonnull.median(), "max": nonnull.max(),
            }.items()}
            counts, edges = np.histogram(nonnull.astype(float), bins=min(30, max(5, nunique)))
            col["hist"] = {"counts": counts.tolist(), "edges": [float(e) for e in edges]}
            col["box"] = box_stats(nonnull)  # 상자그림 띠 · IQR 이상치 개수
            if nunique <= 15:  # 값 종류가 적으면 구간 대신 값별 막대 (0/1, 별점 등)
                vc = nonnull.value_counts().sort_index()
                col["values"] = [{"value": _to_py(k), "count": int(v)} for k, v in vc.items()]
            x = nonnull.astype(float)
            if len(x) > 2 and x.min() > 0 and x.skew() > 1:  # 오른쪽 꼬리가 긴 양수 → 로그 구간 히스토그램도
                lc, le = np.histogram(np.log10(x), bins=30)
                col["hist_log"] = {"counts": lc.tolist(), "edges": [float(10 ** e) for e in le]}
        else:
            vc = nonnull.astype(str).value_counts().head(20)
            col["top"] = [{"value": k, "count": int(v)} for k, v in vc.items()]
            if kind == "categorical" and parse_dates(s, probe_only=True) is not None:
                col["date_like"] = True  # 날짜로 읽히는 문자열 열 → 추세 그래프 후보
        columns.append(col)

    num = df.select_dtypes(include="number")
    num = num.loc[:, [c for c in num.columns if not next(x for x in columns if x["name"] == str(c))["id_like"]]]
    corr = None
    if num.shape[1] >= 2:
        num = num.iloc[:, :30]
        cm = num.corr().round(3)
        corr = {"columns": [str(c) for c in cm.columns],
                "matrix": [[_to_py(v) for v in row] for row in cm.to_numpy()]}

    suggested = next((c["name"] for c in columns if TARGET_HINT.match(c["name"])), None)
    if suggested is None:
        candidates = [c for c in columns if not c["id_like"]]
        suggested = (candidates or columns)[-1]["name"]

    return {
        "dataset": ds,
        "n_rows": n,
        "n_cols": df.shape[1],
        "columns": columns,
        "correlation": corr,
        "suggested_target": suggested,
    }


def preview(ds: dict, n: int = 100) -> dict:
    df = read_dataset(ds).head(n)
    return json.loads(df.to_json(orient="split", index=False, date_format="iso"))
