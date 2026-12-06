"""실험 스펙 검증과 Python/R 코드 생성 (Jinja2 템플릿)."""

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from . import components, datasets, store
from .config import TEMPLATES_DIR
from .registry import SpecError, get_algorithm, load_registry, resolve_hyperparams

TASK_LABEL = {"regression": "회귀", "classification": "분류", "test": "가설검정", "clustering": "군집", "anomaly": "이상치 탐지", "reduction": "차원축소", "forecast": "시계열 예측", "survival": "생존분석", "recommend": "추천"}
R_ENCODING = {"utf-8-sig": "UTF-8-BOM", "utf-8": "UTF-8", "cp949": "CP949", "latin-1": "latin1"}


def py_literal(v: Any) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(py_literal(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{py_literal(k)}: {py_literal(x)}" for k, x in v.items()) + "}"
    if v is None:
        return "None"
    return repr(v)


def r_literal(v: Any) -> str:
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "c(" + ", ".join(r_literal(x) for x in v) + ")"
    if v is None:
        return "NULL"
    return repr(v)


_env = Environment(
    loader=FileSystemLoader(str(TEMPLATES_DIR)),
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
    undefined=StrictUndefined,
)
_env.filters["py"] = py_literal
_env.filters["r"] = r_literal
_env.filters["oneline"] = lambda s: " ".join(str(s).split())  # 주석 안에 넣을 때 줄바꿈 제거


@dataclass
class Spec:
    dataset: dict
    algo: dict
    task: str
    target: str
    features: list[str]
    group: str | None
    hyperparams: dict
    test_size: float
    seed: int
    warnings: list[str] = field(default_factory=list)
    cv_folds: int = 0  # 0 = 교차검증 안 함
    num_features: list[str] | None = None  # 비지도학습: 수치형으로 다룰 피처 (Python·R이 같은 열을 같은 방식으로 처리하도록 엔진이 정함)
    deep: bool = False  # 심화 진단 (순열 중요도 · 부분의존도 · 데이터 크기별 학습 곡선) — 머신러닝 템플릿만, 기본 끔 (위치 인자 순서를 바꾸지 않도록 맨 끝)
    impute: str = "median"  # 수치형 결측 대체: median · knn · iterative (머신러닝 템플릿만)
    flag_cols: list[str] = field(default_factory=list)  # 결측 표시 열을 붙일 피처 (데이터에 빈 칸이 있는 피처, '결측 표시'를 켰을 때만)


def build_spec(payload: dict) -> Spec:
    ds = store.get_dataset(payload.get("dataset_id", ""))
    if not ds:
        raise SpecError("데이터셋을 먼저 선택해 주세요.")
    algo = get_algorithm(payload.get("algorithm_id", ""))
    components.require(algo.get("requires"))
    df = datasets.read_dataset(ds)
    cols = [str(c) for c in df.columns]
    if algo["input_mode"] == "unsupervised":
        return _unsupervised_spec(ds, algo, df, cols, payload)
    if algo["input_mode"] == "timeseries":
        return _timeseries_spec(ds, algo, df, cols, payload)
    if algo["input_mode"] == "survival":
        return _survival_spec(ds, algo, df, cols, payload)
    if algo["input_mode"] == "recommend":
        return _recommend_spec(ds, algo, df, cols, payload)

    target = payload.get("target")
    if target not in cols:
        raise SpecError("타겟 변수를 선택해 주세요.")
    y = df[target]
    warnings: list[str] = []

    try:
        test_size = float(payload.get("test_size", 0.2))
        seed = int(payload.get("seed", 42))
    except (TypeError, ValueError):
        raise SpecError("테스트 비율과 랜덤 시드는 숫자여야 합니다.") from None
    if not 0.1 <= test_size <= 0.5:
        raise SpecError("테스트 비율은 0.1 ~ 0.5 사이여야 합니다.")
    if not 0 <= seed < 2**31:
        raise SpecError("랜덤 시드는 0 이상 2147483647 이하의 정수여야 합니다.")
    try:
        cv_folds = int(payload.get("cv_folds") or 0)
    except (TypeError, ValueError):
        raise SpecError("교차검증 조각 수는 숫자여야 합니다.") from None
    if cv_folds and not 3 <= cv_folds <= 10:
        raise SpecError("교차검증 조각 수는 3 ~ 10 사이여야 합니다 (끄려면 0).")

    group = None
    features: list[str] = []
    if algo["input_mode"] == "group":
        task = "test"
        if datasets.column_kind(y) != "numeric":
            raise SpecError(f"{algo['name']}의 타겟은 수치형이어야 합니다. '{target}'은 수치형이 아닙니다.")
        group = payload.get("group")
        if group not in cols or group == target:
            raise SpecError("두 그룹을 나누는 그룹 변수를 선택해 주세요.")
        levels = df[group].dropna().astype(str).nunique()
        lo, hi = algo.get("group_levels", [2, 2])
        if not lo <= levels <= hi:
            need = f"정확히 {lo}개" if lo == hi else f"{lo}~{hi}개"
            raise SpecError(f"그룹 변수 '{group}'의 수준이 {levels}개입니다. {algo['name']}은(는) {need}여야 합니다.")
        small = df[[target, group]].dropna().groupby(df[group].astype(str))[target].count()
        if small.min() < 2:
            raise SpecError(f"그룹 '{small.idxmin()}'의 값이 {small.min()}개뿐입니다. 그룹마다 2개 이상 필요합니다.")
    else:
        task = payload.get("task") or datasets.infer_task(y)
        if task not in algo["tasks"]:
            names = "/".join(TASK_LABEL[t] for t in algo["tasks"])
            raise SpecError(f"{algo['name']}은(는) {names} 문제에만 쓸 수 있습니다 (현재: {TASK_LABEL.get(task, task)}).")
        if task == "regression" and datasets.column_kind(y) != "numeric":
            raise SpecError(f"회귀의 타겟은 수치형이어야 합니다. '{target}'은 수치형이 아닙니다.")
        if algo.get("binary_only") and y.dropna().nunique() != 2:
            raise SpecError(f"{algo['name']}은(는) 클래스가 2개인 타겟만 지원합니다 (현재 {y.dropna().nunique()}개).")
        features = [f for f in payload.get("features") or [] if f in cols and f != target]
        if not features:
            raise SpecError("피처를 하나 이상 선택해 주세요.")
        if task == "classification":
            counts = y.dropna().astype(str).value_counts()
            rare = counts[counts < 2].index.tolist()
            if rare:
                raise SpecError(f"행이 1개뿐인 클래스가 있어 학습/테스트로 나눌 수 없습니다: {', '.join(rare[:5])}. "
                                "해당 행을 빼거나 다른 클래스와 합쳐 주세요.")
        if task == "classification" and y.dropna().nunique() > 50:
            warnings.append(f"타겟 클래스가 {y.dropna().nunique()}개로 매우 많습니다. 회귀 문제가 아닌지 확인해 보세요.")
        num = df[features].select_dtypes(include="number")
        if task == "regression" and pd.api.types.is_numeric_dtype(y) and not num.empty:
            corr = num.corrwith(y).abs()
            leaky = corr[corr > 0.99].index.tolist()
            if leaky:
                warnings.append(f"타겟과 거의 같은 피처가 있습니다 (데이터 누수 의심): {', '.join(map(str, leaky))}")
        n_rows = int(y.notna().sum())
        if algo["id"] == "tabnet" and n_rows < 1000:
            warnings.append(f"데이터가 {n_rows:,}행으로 작습니다. TabNet은 수천 행 이상에서 힘을 쓰는 모델이라, 이 크기에서는 "
                            "랜덤포레스트·LightGBM 같은 트리 모델이 더 정확하고 빠를 가능성이 큽니다. 함께 실행해 비교해 보세요.")

    if task == "test":
        cv_folds = 0  # 가설검정은 학습/평가가 없어 교차검증 대상이 아님
    elif cv_folds:
        if algo["part"] == "statistics":
            rows = df[features + [target]].dropna()
        else:
            rows = df[df[target].notna()]
        if len(rows) < cv_folds * 2:
            raise SpecError(f"행이 {len(rows)}개라 {cv_folds}겹 교차검증을 할 수 없습니다. 조각 수를 줄이세요.")
        if task == "classification":
            counts = rows[target].astype(str).value_counts()
            if counts.min() < cv_folds:
                raise SpecError(
                    f"{cv_folds}겹 교차검증을 하려면 클래스마다 행이 {cv_folds}개 이상 필요합니다. "
                    f"'{counts.idxmin()}' 클래스는 {counts.min()}개뿐입니다. 조각 수를 {max(3, int(counts.min()))} 이하로 줄이세요."
                    if counts.min() >= 3 else
                    f"'{counts.idxmin()}' 클래스의 행이 {counts.min()}개뿐이라 교차검증을 할 수 없습니다.")

    hp = resolve_hyperparams(algo, task, payload.get("hyperparams"))
    if algo["template"] == "select":
        features = _check_select(algo, df, task, target, features, hp, test_size, warnings)
        if cv_folds:
            warnings.append("특성 선택은 교차검증 없이 학습/테스트 한 번으로 '전체 피처 vs 고른 피처'를 비교합니다 (교차검증 설정은 쓰지 않음).")
        cv_folds = 0  # 특성 선택은 학습/테스트 한 번으로 '전체 피처 vs 고른 피처'를 비교 (교차검증 없음)
    deep = bool(payload.get("deep_diagnostics")) and algo["template"] == "ml"
    impute, flag_cols = _impute_settings(payload, algo, df, target, features)
    if payload.get("missing_flag") and algo["template"] == "ml" and not flag_cols:
        warnings.append("고른 피처에 빈 칸이 없어 결측 표시 열을 붙이지 않았습니다.")
    return Spec(ds, algo, task, target, features, group, hp, test_size, seed, warnings, cv_folds, deep=deep, impute=impute, flag_cols=flag_cols)


IMPUTE_METHODS = ("median", "knn", "iterative")


def _impute_settings(payload: dict, algo: dict, df: pd.DataFrame, target: str, features: list[str]) -> tuple[str, list[str]]:
    """결측 대체 방식 + 결측 표시 열. 머신러닝 템플릿에서만 (다른 모델은 각자 방식: 통계 모델은 결측 행 제외 등).
    표시 열은 생성 코드가 아니라 여기서 정한다 → Python·R·교차검증 조각마다 같은 열 구성."""
    impute = payload.get("impute") or "median"
    if impute not in IMPUTE_METHODS:
        raise SpecError(f"알 수 없는 결측 대체 방식입니다: {impute} (가능: {', '.join(IMPUTE_METHODS)})")
    if algo["template"] != "ml":
        return "median", []
    if not payload.get("missing_flag"):
        return impute, []
    clash = [f for f in features if f"missingindicator_{f}" in df.columns]
    if clash:
        raise SpecError(f"`missingindicator_{clash[0]}` 열이 이미 있어 결측 표시 열 이름이 겹칩니다. 결측 표시를 끄거나 열 이름을 바꾸세요.")
    rows = df[df[target].notna()]
    return impute, [f for f in features if rows[f].isna().any()]


def _check_select(algo: dict, df: pd.DataFrame, task: str, target: str, features: list[str], hp: dict, test_size: float,
                  warnings: list[str]) -> list[str]:
    """특성 선택: 고를 수 · 행 수 · 원-핫 열 수가 맞는지. 쓸 수 없는 피처(전부 결측·값 하나)는 빼고 남은 피처를 돌려준다."""
    rows_df = df[df[target].notna()]
    bad = [f for f in features if rows_df[f].dropna().astype(str).nunique() <= 1]
    if bad:  # 값이 하나뿐이거나 전부 비어 있으면 정보가 없고, R의 원-핫·결측 대체가 실패함
        warnings.append(f"값이 하나뿐이거나 전부 비어 있는 피처는 뺐습니다: {', '.join(bad[:10])}")
        features = [f for f in features if f not in bad]
    if task == "classification":
        counts = rows_df[target].astype(str).value_counts()
        need = next(c for c in range(2, 10**6) if c - math.ceil(c * test_size) >= 2)
        if counts.min() < need:
            raise SpecError(f"'{counts.idxmin()}' 클래스의 행이 {counts.min()}개뿐입니다. 특성 선택은 학습 데이터에 클래스마다 2행 이상이 "
                            f"필요해 {need}개 이상이어야 합니다. 해당 행을 빼거나 다른 클래스와 합쳐 주세요.")
    if len(features) < 2:
        raise SpecError("특성 선택에는 피처가 2개 이상 필요합니다.")
    k = hp.get("n_select")
    if k is not None and k >= len(features):
        raise SpecError(f"고를 피처 수({k})는 전체 피처 수({len(features)})보다 작아야 합니다. 고를 수를 줄이거나 피처를 더 고르세요.")
    rows = int(df[target].notna().sum())
    if algo.get("max_rows") and rows > algo["max_rows"]:
        raise SpecError(f"{algo['name']}은(는) {algo['max_rows']:,}행 이하에만 쓸 수 있습니다 (현재 {rows:,}행). 다른 선택 방법을 쓰세요.")
    if algo["id"] == "permutation_select" and rows * (1 - test_size) < 40:
        raise SpecError(f"순열 중요도는 학습 데이터를 다시 나눠 검증하므로 행이 더 필요합니다 (학습 행 {int(rows * (1 - test_size))}개, 40개 이상).")
    cats = [f for f in features if not (pd.api.types.is_numeric_dtype(df[f]) or pd.api.types.is_bool_dtype(df[f]))]
    p = len(features) - len(cats) + sum(int(df[f].dropna().astype(str).nunique()) for f in cats)
    if p > MAX_ENCODED:
        raise SpecError(f"원-핫 후 열이 {p:,}개로 너무 많습니다 ({MAX_ENCODED}개 이하). 값의 종류가 많은 범주형 피처(ID·자유 입력 등)를 빼세요.")
    many = [f for f in cats if df[f].nunique() > 30]
    if many:
        warnings.append(f"값의 종류가 많은 범주형 피처는 점수가 부풀려지기 쉽습니다: {', '.join(many[:5])}")
    return features


NUMERIC_ONLY = ("factor_analysis", "stat_outlier", "mahalanobis")


def _unsupervised_spec(ds: dict, algo: dict, df: pd.DataFrame, cols: list[str], payload: dict) -> Spec:
    """비지도학습(군집·이상치·차원축소): 타겟 없이 피처만 쓴다. target은 선택 사항인 '정답 비교 열'(학습에는 안 씀)."""
    task = algo["tasks"][0]
    ref = payload.get("target") or ""
    if ref and ref not in cols:
        raise SpecError(f"정답 비교 열 '{ref}'이(가) 데이터에 없습니다.")
    features = [f for f in payload.get("features") or [] if f in cols and f != ref]
    if not features:
        raise SpecError("분석할 피처를 하나 이상 선택해 주세요.")
    warnings: list[str] = []
    empty = [f for f in features if df[f].notna().sum() == 0]
    if empty:
        features = [f for f in features if f not in empty]
        if not features:
            raise SpecError(f"선택한 피처가 모두 비어 있습니다 (값이 전부 결측): {', '.join(empty)}")
        warnings.append(f"값이 전부 비어 있는 피처는 뺐습니다: {', '.join(empty)}")
    # 수치형/범주형은 엔진이 pandas 기준으로 한 번 정해 Python·R 코드에 그대로 넣는다 (R의 T/F → 논리형 같은 자동 변환 차이 방지)
    num_features = [f for f in features if pd.api.types.is_numeric_dtype(df[f]) or pd.api.types.is_bool_dtype(df[f])]
    if algo["id"] in NUMERIC_ONLY:  # 상관행렬·분포 기반이라 수치형만, 값이 모두 같은 열은 퍼짐을 못 구해 뺀다
        dropped = [f for f in features if f not in num_features]
        const = [f for f in num_features if df[f].astype(float).nunique() <= 1]
        if dropped:
            warnings.append(f"{algo['name']}은(는) 수치형 피처만 씁니다. 범주형 피처는 뺐습니다: {', '.join(dropped)}")
        if const:
            warnings.append(f"값이 하나뿐인 피처는 뺐습니다: {', '.join(const)}")
        features = num_features = [f for f in num_features if f not in const]
        if not features:
            raise SpecError(f"{algo['name']}에 쓸 수치형 피처가 없습니다 (값이 여러 가지인 숫자 열을 골라 주세요).")
    try:
        seed = int(payload.get("seed", 42))
    except (TypeError, ValueError):
        raise SpecError("랜덤 시드는 숫자여야 합니다.") from None
    if not 0 <= seed < 2**31:
        raise SpecError("랜덤 시드는 0 이상 2147483647 이하의 정수여야 합니다.")
    n = len(df)
    if n < 10:
        raise SpecError(f"행이 {n}개뿐입니다. 비지도학습에는 10행 이상이 필요합니다.")
    if algo.get("max_rows") and n > algo["max_rows"]:
        raise SpecError(f"{algo['name']}은(는) {algo['max_rows']:,}행 이하에만 쓸 수 있습니다 (현재 {n:,}행). "
                        "행이 많으면 K-평균이나 아이솔레이션 포레스트를 쓰세요.")
    if ref:
        levels = df[ref].dropna().astype(str).nunique()
        if levels < 2:
            raise SpecError(f"정답 비교 열 '{ref}'에 값이 {levels}가지뿐이라 비교할 수 없습니다.")
        if task == "anomaly" and levels != 2:
            raise SpecError(f"이상치 탐지의 정답 비교 열은 값이 2가지(정상/이상)여야 합니다. '{ref}'은(는) {levels}가지입니다.")
        if task in ("clustering", "reduction") and levels > 50:
            warnings.append(f"정답 비교 열 '{ref}'의 값이 {levels}가지로 많습니다. 범주형 정답(품종·등급 등)일 때 비교가 의미 있습니다.")
    hp = resolve_hyperparams(algo, task, payload.get("hyperparams"))
    if task == "reduction":
        warnings.extend(_check_reduction(algo, df, features, num_features, hp, n))
        return Spec(ds, algo, task, ref, features, None, hp, 0.2, seed, warnings, 0, num_features)
    k = hp.get("n_clusters") or hp.get("n_components")
    if k and k >= n:
        raise SpecError(f"군집 수({k})가 행 수({n})보다 작아야 합니다.")
    distinct = len(df[features].drop_duplicates())
    if k and k > distinct:
        if algo["id"] in ("kmeans", "gmm"):
            raise SpecError(f"서로 다른 행이 {distinct}가지뿐이라 군집 {k}개를 만들 수 없습니다. 군집 수를 {distinct} 이하로 줄이세요.")
        warnings.append(f"서로 다른 행이 {distinct}가지뿐이라 군집 {k}개 중 일부는 같은 값끼리 억지로 나뉩니다.")
    if algo["id"] == "mahalanobis" and hp.get("robust", True):
        heavy = [f for f in features if df[f].astype(float).value_counts(normalize=True, dropna=False).iloc[0] >= 0.5]
        if heavy:
            raise SpecError(f"값 하나가 행의 절반 이상인 변수가 있어 로버스트 추정(가장 촘촘한 절반)이 그 값에 갇힙니다: {', '.join(heavy)}. "
                            "로버스트 추정을 끄거나 그 변수를 빼세요.")
    if algo["id"] == "stat_outlier" and hp.get("method", "iqr") != "zscore":
        flat = []
        for f in features:
            v = df[f].astype(float)
            v = v.fillna(v.median())
            q1, q3 = v.quantile([0.25, 0.75])
            if (q3 - q1 if hp.get("method", "iqr") == "iqr" else (v - v.median()).abs().median()) == 0:
                flat.append(f)
        if flat:
            warnings.append(f"값 대부분이 같아 {'IQR' if hp.get('method', 'iqr') == 'iqr' else 'MAD'}가 0인 열은 기준을 정할 수 없어 건너뜁니다: {', '.join(flat)}. "
                            "이런 열은 기준을 zscore로 바꾸면 봅니다.")
    if distinct < 0.7 * n and algo["id"] not in NUMERIC_ONLY:
        warnings.append(f"같은 값을 가진 행이 많습니다 (서로 다른 행 {distinct:,} / {n:,}). "
                        + ("거리가 0인 이웃이 많아 이상 점수가 같아지면 이상치가 하나도 표시되지 않을 수 있습니다."
                           if task == "anomaly" else "거리 기반 군집은 같은 값 묶음을 그대로 군집으로 볼 수 있습니다."))
    if algo["id"] == "gmm" and not num_features:
        warnings.append("피처가 모두 범주형(0/1)이라 가우시안 분포 가정이 맞지 않습니다. R(mclust)은 공분산을 추정하지 못해 실패할 수 있습니다.")
    if algo["id"] == "mahalanobis" and len(features) * 2 >= n:
        raise SpecError(f"변수 {len(features)}개로 공분산을 추정하려면 행이 변수 수의 2배보다 많아야 합니다 (현재 {n}행).")
    if hp.get("n_neighbors") and hp["n_neighbors"] >= n:
        raise SpecError(f"이웃 수({hp['n_neighbors']})가 행 수({n})보다 작아야 합니다.")
    if len(features) > 1 and df[features].select_dtypes(exclude="number").shape[1] == len(features):
        warnings.append("피처가 모두 범주형입니다. 원-핫으로 바꿔 거리를 재므로 군집이 범주 조합대로 갈라지기 쉽습니다.")
    return Spec(ds, algo, task, ref, features, None, hp, 0.2, seed, warnings, 0, num_features)


SEASON_BY_DAYS = ((0.009, 0.012, 96), (0.019, 0.023, 48), (0.03, 0.05, 24), (0.9, 1.1, 7), (6.5, 7.5, 52), (27, 32, 12),
                  (88, 93, 4))  # (최소·최대 간격(일), 주기): 15분 96, 30분 48, 시간 24, 일 7, 주 52, 월 12, 분기 4


def infer_period(times: pd.Series) -> tuple[int, str]:
    """시간 열 간격으로 계절 주기를 추정한다: 시간별 24, 일별 7, 주별 52, 월별 12, 분기 4, 그 밖에는 계절성 없음(1)."""
    if pd.api.types.is_numeric_dtype(times):
        return 1, "숫자 시간 열(연도 등)"
    dt = pd.to_datetime(times.astype(str), errors="coerce", format="mixed")
    if dt.isna().mean() > 0.1 or len(dt) < 3:
        return 1, "날짜로 읽을 수 없는 시간 열"
    days = dt.diff().dropna().dt.total_seconds().median() / 86400
    if 0.9 <= days <= 1.1 and (dt.dt.dayofweek < 5).all() and len(dt) >= 10:
        return 5, "평일(영업일) 데이터"  # 월~금만 있으면 한 주 = 5행
    for lo, hi, period in SEASON_BY_DAYS:
        if lo <= days <= hi:
            return period, {96: "15분 간격", 48: "30분 간격", 24: "시간별", 7: "일별", 52: "주별", 12: "월별", 4: "분기별"}[period] + " 데이터"
    return 1, f"간격 {days:g}일"


def _timeseries_spec(ds: dict, algo: dict, df: pd.DataFrame, cols: list[str], payload: dict) -> Spec:
    """시계열 예측: 타겟(값) 하나를 시간 순서대로 쓴다. group = 시간 열(선택, 순서·그래프 축·계절 주기 추정용)."""
    if algo.get("series"):
        return _panel_spec(ds, algo, df, cols, payload)
    target = payload.get("target")
    if target not in cols:
        raise SpecError("예측할 값(시계열) 열을 선택해 주세요.")
    if datasets.column_kind(df[target]) != "numeric":
        raise SpecError(f"시계열 예측의 값 열은 수치형이어야 합니다. '{target}'은 수치형이 아닙니다.")
    time_col = payload.get("group") or None
    if time_col and (time_col not in cols or time_col == target):
        raise SpecError("시간 열을 다시 선택해 주세요 (값 열과 달라야 합니다).")
    try:
        test_size = float(payload.get("test_size", 0.2))
    except (TypeError, ValueError):
        raise SpecError("검증 비율은 숫자여야 합니다.") from None
    if not 0.1 <= test_size <= 0.5:
        raise SpecError("검증 비율은 0.1 ~ 0.5 사이여야 합니다.")
    warnings: list[str] = []
    y = pd.to_numeric(df[target], errors="coerce")
    ok = y.notna().to_numpy().nonzero()[0]
    if len(ok) == 0:
        raise SpecError(f"'{target}' 열의 값이 모두 비어 있습니다.")
    y = y.iloc[ok[0]:ok[-1] + 1]
    n = len(y)
    if algo.get("max_rows") and n > algo["max_rows"]:
        raise SpecError(f"{algo['name']}은(는) {algo['max_rows']:,}시점 이하에만 쓸 수 있습니다 (현재 {n:,}시점). 기간을 줄이거나 더 큰 단위(일→주)로 모아 주세요.")
    gaps = int(y.isna().sum())
    if gaps > 0.2 * n:
        raise SpecError(f"값이 빈 시점이 {gaps}개({gaps / n:.0%})로 너무 많습니다. 빈 시점을 채우거나 기간을 줄여 주세요.")
    if gaps:
        warnings.append(f"중간의 빈 값 {gaps}개는 앞뒤 값을 직선으로 이어 채웠습니다.")
    if (ok[0], ok[-1]) != (0, len(df) - 1):
        warnings.append(f"앞뒤의 빈 값을 잘라 {n}시점을 썼습니다.")
    hp = resolve_hyperparams(algo, "forecast", payload.get("hyperparams"))
    if hp["log"] and algo["template"] == "demand" and (y.dropna() < 0).any():
        raise SpecError("로그 변환(log(1+값))은 값에 음수가 없을 때만 쓸 수 있습니다. 로그 변환을 끄세요.")
    if hp["log"] and algo["template"] != "demand" and (y.dropna() <= 0).any():
        raise SpecError("로그 변환은 값이 모두 0보다 클 때만 쓸 수 있습니다. 로그 변환을 끄세요.")
    period, why = 1, "시간 열 없음"
    if time_col:
        times = df[time_col].iloc[ok[0]:ok[-1] + 1]
        if times.isna().any():
            raise SpecError(f"시간 열 '{time_col}'에 빈 값이 있습니다. 빈 시점을 채우거나 시간 열 없이 실행하세요.")
        order = times if pd.api.types.is_numeric_dtype(times) else pd.to_datetime(times.astype(str), errors="coerce", format="mixed")
        if order.isna().any():
            warnings.append(f"시간 열 '{time_col}'에 날짜로 읽을 수 없는 값이 있어, 읽을 수 있는 값으로만 순서를 확인했습니다.")
        order = order.dropna()
        if len(order):
            if order.duplicated().any():
                raise SpecError(f"시간 열 '{time_col}'에 같은 시점이 여러 번 있습니다 (예: {times[order.duplicated()].iloc[0]}). "
                                "시점마다 한 행이 되도록 합계·평균으로 모아 주세요.")
            if not order.is_monotonic_increasing:
                raise SpecError(f"데이터가 시간 순서대로 정렬되어 있지 않습니다 ('{time_col}' 기준). 오래된 시점부터 정렬해 다시 올려 주세요.")
        period, why = infer_period(times)
        if len(order) >= 3:  # 간격이 고르지 않으면(빠진 날짜·연도) 시차의 뜻이 달라짐
            step = order.diff().dropna()
            uneven = float((step != step.median()).mean()) if pd.api.types.is_numeric_dtype(order) else \
                float(((step - step.median()).abs() > step.median() * 0.15).mean())
            if uneven > 0.01 and period not in (12, 4, 5):  # 월·분기(달 길이)·영업일(주말)은 원래 간격이 조금씩 다름
                warnings.append(f"시간 간격이 고르지 않습니다 (간격의 {uneven:.0%}가 보통과 다름). 빠진 시점이 있으면 "
                                "그 시점을 채운(빈 값으로 둔) 행을 넣어 주세요 — 빈 값은 직선 보간합니다.")
        if pd.api.types.is_numeric_dtype(times) and times.between(100001, 999912).all() and (times % 100).between(1, 12).all():
            warnings.append(f"시간 열 '{time_col}'이(가) 연월(YYYYMM) 숫자로 보입니다. '2024-01'처럼 날짜 문자로 바꾸면 월별 계절 주기(12)를 자동으로 잡습니다.")
    n_test = 0 if algo["template"] == "ts_anomaly" else max(1, int(n * test_size + 0.5))  # 이상 탐지는 검증 구간 없이 전체를 분해
    n_train = n - n_test
    hp["n_test"] = n_test
    if hp["season"] == "auto":
        if period > 1 and not _season_fits(algo, hp, n_train, period):  # 자동으로 잡은 주기가 데이터에 비해 길면 계절성 없이
            warnings.append(f"계절 주기: {why} → {period}시점 주기는 학습 구간({n_train}시점)에 비해 길어 계절성 없이 맞춥니다.")
            period = 1
        else:
            warnings.append(f"계절 주기: {why} → " + (f"{period}시점 주기로 보았습니다." if period > 1 else "계절성 없이 맞춥니다."))
        hp["period"] = period
    else:
        hp["period"] = 1 if hp["season"] == "none" else int(hp["season"])
    if y.dropna().nunique() <= 1:
        raise SpecError(f"'{target}' 열의 값이 모두 같아 예측할 변화가 없습니다.")
    s = hp["period"]
    if algo["template"] == "ts_anomaly":
        if s <= 1:
            raise SpecError("STL 분해에는 계절 주기가 필요합니다. " + (f"시간 열로 정한 주기({period}시점)가 데이터 길이({n}시점)에 비해 길거나 계절성이 없는 간격입니다. "
                            if time_col else "시간 열을 고르거나 ") + "계절 주기(7·12·24 등)를 직접 정해 주세요. "
                            "주기가 없는 값 하나의 이상은 통계적 이상치(IQR)로 찾을 수 있습니다.")
        if n < 2 * s + 1:
            raise SpecError(f"계절 주기 {s}로 분해하려면 두 주기 이상({2 * s + 1}시점)이 필요합니다 (현재 {n}시점).")
        sw = hp["seasonal_window"] | 1  # 홀수로
        tw = math.ceil(1.5 * s / (1 - 1.5 / sw))
        hp["seasonal_window"], hp["trend_window"] = sw, tw + (tw % 2 == 0)  # 추세 창: Cleveland 등(1990) 권장식, 홀수
        hp["low_pass"] = s + 1 + (s % 2)  # 저주파 창: 주기보다 큰 가장 작은 홀수 (Python·R에 같은 값을 넣어 같은 분해)
        return Spec(ds, algo, "forecast", target, [], time_col, hp, 0.0, 42, warnings, 0)
    if n_train < 10:
        raise SpecError(f"학습 구간이 {n_train}시점뿐입니다. 시계열 예측에는 학습 구간 10시점 이상이 필요합니다 (검증 비율을 줄이거나 데이터를 늘리세요).")
    if s > 1 and n_train < 2 * s + 2:
        raise SpecError(f"계절 주기 {s}로 맞추려면 학습 구간에 두 주기 이상({2 * s + 2}시점)이 필요합니다 (현재 {n_train}시점). "
                        "계절 주기를 '없음'으로 하거나 더 긴 데이터를 쓰세요.")
    if algo["id"] == "patchtst":
        h = max(n_test, hp["horizon"])  # 한 번에 예측하는 길이 (검증 구간과 미래 중 긴 쪽)
        room = n_train - h + 1 - 8  # 학습 창이 8개 이상 나오는 가장 긴 입력 길이
        if hp["lookback"] and hp["lookback"] < max(hp["patch_len"], 8):
            raise SpecError(f"입력 구간({hp['lookback']}시점)은 8시점 이상이고 조각 길이({hp['patch_len']}) 이상이어야 합니다. 입력 구간을 늘리거나 0(자동)으로 두세요.")
        lookback = min(hp["lookback"] or max(2 * s, 24, 2 * hp["patch_len"]), room)
        if lookback < max(hp["patch_len"], 8):
            raise SpecError(f"PatchTST는 '최근 입력 구간 + 앞으로 {h}시점'짜리 학습 창이 8개 이상 필요한데, 학습 구간 {n_train}시점으로는 부족합니다. "
                            "미래 예측 기간·검증 비율을 줄이거나 더 긴 데이터를 쓰세요.")
        if hp["lookback"] and lookback < hp["lookback"]:
            warnings.append(f"입력 구간 {hp['lookback']}시점은 학습 창이 너무 적어져 {lookback}시점으로 줄였습니다.")
        hp["lookback_used"] = lookback
    features = _exog_features(algo, df, cols, payload, target, time_col, warnings) if algo.get("exog") else []
    if algo["id"] == "lgbm_demand":
        lags, rolls = _demand_lags(s, n_train)
        hp["lags"], hp["rolls"] = lags, rolls
        if n_train - max(lags + rolls) < 30:
            raise SpecError(f"LightGBM 수요예측은 시차 피처를 만든 뒤에도 학습 시점이 30개 이상 필요합니다 (현재 학습 {n_train}시점). 데이터를 늘리거나 검증 비율을 줄이세요.")
    if algo["id"] == "sarimax":
        d = hp["d"] + (hp["D"] if s > 1 else 0) * s
        n_exog = sum(1 if datasets.column_kind(df[f]) == "numeric" else max(1, df[f].nunique() - 1) for f in features)  # 범주형은 원-핫 열 수
        k = hp["p"] + hp["q"] + ((hp["P"] + hp["Q"]) * s if s > 1 else 0) + n_exog + (2 * hp["fourier"] if hp["yearly"] else 0)
        if n_train - d <= k + 10:
            raise SpecError(f"차분 후 남는 학습 시점({n_train - d})이 추정할 계수({k}개)에 비해 너무 적습니다. 차수·영향 변수·연간 곡선 굴곡 수를 줄이세요.")
    if algo["id"] == "arima":
        d = hp["d"] + (hp["D"] if s > 1 else 0) * s
        k = hp["p"] + hp["q"] + ((hp["P"] + hp["Q"]) * s if s > 1 else 0)
        if n_train - d <= k + 2:
            raise SpecError(f"차분 후 남는 학습 시점({n_train - d})이 차수에 비해 너무 적습니다. 차수를 줄이거나 검증 비율을 줄이세요.")
        if hp["auto"] and n_train > 1500:
            raise SpecError("차수 자동 탐색은 학습 구간 1,500시점 이하에서만 쓸 수 있습니다 (조합마다 모형을 다시 맞춰 오래 걸림).")
    seed = 42
    return Spec(ds, algo, "forecast", target, features, time_col, hp, test_size, seed, warnings, 0)


MAX_SERIES = 500


def _panel_spec(ds: dict, algo: dict, df: pd.DataFrame, cols: list[str], payload: dict) -> Spec:
    """여러 시계열(매장×상품 등): target = 값, group = 시간 열(필수), features = 시계열을 나누는 열 0~2개."""
    target, time_col = payload.get("target"), payload.get("group") or None
    if target not in cols:
        raise SpecError("예측할 값(판매량 등) 열을 선택해 주세요.")
    if datasets.column_kind(df[target]) != "numeric":
        raise SpecError(f"예측할 값 열은 수치형이어야 합니다. '{target}'은 수치형이 아닙니다.")
    if not time_col or time_col not in cols or time_col == target:
        raise SpecError("시간 열(날짜·주·월)을 선택해 주세요. 여러 시계열을 같은 시점끼리 맞추는 데 필요합니다.")
    keys = list(dict.fromkeys(f for f in payload.get("features") or [] if f in cols and f not in (target, time_col)))
    if len(keys) > 2:
        raise SpecError("시계열을 나누는 열은 2개까지 고를 수 있습니다 (예: 매장, 상품).")
    try:
        test_size = float(payload.get("test_size", 0.2))
    except (TypeError, ValueError):
        raise SpecError("검증 비율은 숫자여야 합니다.") from None
    if not 0.05 <= test_size <= 0.5:
        raise SpecError("검증 비율은 0.05 ~ 0.5 사이여야 합니다.")
    warnings: list[str] = []
    d = df[[time_col, target] + keys].dropna()
    if len(d) < len(df):
        warnings.append(f"사용하는 열 중 빈 값이 있는 {len(df) - len(d):,}행을 빼고 {len(d):,}행으로 분석합니다.")
    if algo.get("max_rows") and len(d) > algo["max_rows"]:
        raise SpecError(f"{algo['name']}은(는) {algo['max_rows']:,}행 이하에만 쓸 수 있습니다 (현재 {len(d):,}행). 기간을 줄이거나 더 큰 단위(일→주)로 모아 주세요.")
    if (pd.to_numeric(d[target], errors="coerce") < 0).any():
        raise SpecError(f"'{target}'에 음수가 있습니다. 수요(판매량)는 0 이상이어야 합니다 (반품은 빼고 모아 주세요).")
    if pd.api.types.is_numeric_dtype(d[time_col]):
        t = d[time_col].astype(float)
    else:
        t = pd.to_datetime(d[time_col].astype(str), errors="coerce", format="mixed")
        if t.isna().mean() > 0.1:
            raise SpecError(f"시간 열 '{time_col}'을(를) 날짜로 읽을 수 없습니다 (예: {d[time_col].iloc[0]}). 날짜·숫자 시간 열을 고르세요.")
        if t.isna().any():
            warnings.append(f"시간 열에서 날짜로 읽을 수 없는 {int(t.isna().sum())}행을 뺍니다.")
    for k in keys:
        if datasets.column_kind(df[k]) == "datetime":
            raise SpecError(f"'{k}'는 날짜 열입니다. 시계열을 나누는 열에는 매장·상품 같은 구분 열을 고르세요.")
    sid = d[keys].astype(str).agg("\x1f".join, axis=1) if keys else pd.Series("", index=d.index)
    ok = t.notna()
    ti, T, off = _panel_grid(t[ok])
    if off:
        raise SpecError(f"시간 간격이 일정하지 않습니다 ({off:,}행이 일정한 간격의 시점에 맞지 않음). "
                        "주·일·월처럼 한 가지 간격으로 모은 데이터를 쓰세요 (예: 주별이면 모든 날짜가 같은 요일).")
    if T > 5000:
        raise SpecError(f"시점이 {T:,}개로 너무 많습니다 (5,000개 이하). 일→주처럼 더 큰 단위로 모아 주세요.")
    pair = pd.DataFrame({"s": sid[ok], "t": ti})
    if pair.duplicated().any():
        ex = d[ok][pair.duplicated().to_numpy()].iloc[0]
        raise SpecError(f"같은 시계열·같은 시점의 행이 여러 개 있습니다 (예: {', '.join(f'{c}={ex[c]}' for c in [time_col] + keys)}). "
                        + ("시계열을 나누는 열(매장·상품)을 고르거나, " if not keys else "") + "시점마다 한 행이 되도록 합계로 모아 주세요.")
    n_series, times = pair["s"].nunique(), pd.Series(np.sort(t[ok].unique()))
    if n_series > MAX_SERIES:
        raise SpecError(f"시계열이 {n_series:,}개로 너무 많습니다 ({MAX_SERIES}개 이하). 상품을 묶거나 일부만 골라 주세요.")
    if n_series == 1 and not keys:
        warnings.append("시계열을 나누는 열을 고르지 않아 전체를 시계열 하나로 봅니다.")
    cells = n_series * T
    if cells - len(pair) > 0:
        warnings.append(f"기록이 없는 (시계열, 시점) {cells - len(pair):,}칸은 판매 0으로 채웁니다 (전체의 {(cells - len(pair)) / cells:.0%}).")
    hp = resolve_hyperparams(algo, "forecast", payload.get("hyperparams"))
    n_test = max(1, int(T * test_size + 0.5))
    min_train = 10
    folds = hp["folds"]
    period, why = infer_period(times.astype(str) if not pd.api.types.is_numeric_dtype(times) else times)
    if hp["season"] != "auto":
        period, why = (1, "계절성 없음") if hp["season"] == "none" else (int(hp["season"]), "직접 지정")
    lags: list[int] = []
    rolls: list[int] = []
    while True:
        first_train = T - n_test * folds
        if algo["id"] == "lgbm_global":
            lags, rolls = _panel_lags(period, first_train)
            min_train = max(lags + rolls) + 10
        if first_train >= min_train or folds == 1:
            break
        folds -= 1
    if folds < hp["folds"]:
        warnings.append(f"기간({T}시점)이 짧아 백테스트를 {hp['folds']}회 대신 {folds}회만 합니다.")
    first_train = T - n_test * folds
    if first_train < min_train:
        raise SpecError(f"학습 구간이 {first_train}시점뿐입니다 ({min_train}시점 이상 필요). 검증 비율을 줄이거나 더 긴 데이터를 쓰세요.")
    if period > 1 and first_train < period + 1:
        warnings.append(f"계절 주기 {period}는 학습 구간({first_train}시점)보다 길어 기준선을 '마지막 값'으로 바꿉니다.")
        period = 1
    if algo["id"] == "lgbm_global":
        lags, rolls = _panel_lags(period, first_train)
        hp["lags"], hp["rolls"] = lags, rolls
    warnings.append(f"계절 주기: {why} → " + (f"{period}시점 주기" if period > 1 else "계절성 없음")
                    + f" · 검증 마지막 {n_test}시점 · 백테스트 {folds}회")
    hp.update(period=period, n_test=n_test, folds=folds)
    return Spec(ds, algo, "forecast", target, keys, time_col, hp, test_size, int(payload.get("seed", 42)), warnings, 0)


MAX_EXOG = 30


def _exog_features(algo: dict, df: pd.DataFrame, cols: list[str], payload: dict, target: str, time_col: str | None,
                   warnings: list[str]) -> list[str]:
    """수요예측의 영향 변수(선택): 값 열·시간 열이 아닌 열. 범주형은 값 종류가 너무 많으면 막는다."""
    feats = list(dict.fromkeys(f for f in payload.get("features") or [] if f in cols and f not in (target, time_col)))
    if len(feats) > MAX_EXOG:
        raise SpecError(f"영향 변수는 {MAX_EXOG}개까지 고를 수 있습니다 (현재 {len(feats)}개).")
    for f in feats:
        s = df[f]
        kind = datasets.column_kind(s)
        if s.isna().all():
            raise SpecError(f"영향 변수 '{f}'의 값이 모두 비어 있습니다.")
        if kind != "numeric" and s.nunique() > 20:
            raise SpecError(f"영향 변수 '{f}'는 값의 종류가 {s.nunique()}개로 너무 많습니다 (범주형은 20개 이하). 빼거나 묶어 주세요.")
        if kind == "datetime":
            raise SpecError(f"'{f}'는 날짜 열입니다. 날짜는 시간 열로 고르면 요일·연간 주기를 자동으로 씁니다.")
    if feats:
        warnings.append(f"영향 변수 {len(feats)}개: 검증 구간에는 실제 값을, 미래 예측에는 과거 같은 시기(월·요일)의 평균·최빈값을 가정해 씁니다.")
    return feats


def _panel_grid(t: pd.Series) -> tuple[pd.Series, int, int]:
    """시점 격자 (panel 템플릿과 같은 규칙): 행마다 격자 번호, 격자 길이, 격자에 맞지 않는 행 수.
    숫자는 가장 흔한 간격, 28일 이상 간격은 달력 달 번호, 그 밖의 날짜는 처음~끝을 가장 흔한 간격으로."""
    obs = np.sort(t.unique())
    if len(obs) < 2:
        return pd.Series(0, index=t.index), 1, 0
    if pd.api.types.is_numeric_dtype(t):
        step = float(np.median(np.diff(obs)))
        pos = (t - obs[0]) / step
    else:
        step = pd.Series(obs).diff().median()
        if step >= pd.Timedelta(days=28):
            months = max(1, round(step / pd.Timedelta(days=30.44)))
            mno = t.dt.year * 12 + t.dt.month - 1
            pos = (mno - mno.min()) / months
        else:
            pos = (t - obs[0]) / step
    ti = np.rint(pos).astype(int)
    return ti, int(ti.max()) + 1, int((np.abs(pos - ti) > 1e-6).sum())


def _panel_lags(s: int, n_train: int) -> tuple[list[int], list[int]]:
    """전역 LightGBM의 시차·이동평균 창: 가까운 시차 몇 개 + 한 주기 전 + 짧고 긴 평균 (학습 구간의 절반을 넘는 것은 뺌)."""
    if s == 7:
        lags, rolls = [1, 2, 3, 4, 5, 6, 7, 14, 28], [7, 28]
    elif s == 12:
        lags, rolls = [1, 2, 3, 6, 12], [3, 12]
    else:
        lags, rolls = [1, 2, 3, 4] + ([s] if s > 1 else []), [4, 13]
    cap = max(4, n_train // 2)
    return [k for k in lags if k <= cap] or [1], [w for w in rolls if w <= cap] or [min(3, cap)]


def _demand_lags(s: int, n_train: int) -> tuple[list[int], list[int]]:
    """LightGBM 수요예측의 시차·이동평균 창: 계절 주기에 맞추고, 학습 구간의 1/3을 넘는 것은 뺌."""
    if s == 7:
        lags, rolls = [1, 2, 3, 7, 14, 28], [7, 28]
    elif s > 1:
        lags, rolls = [1, 2, 3, s, 2 * s], [s]
    else:
        lags, rolls = [1, 2, 3, 6], [3, 6]
    cap = max(3, n_train // 3)
    return [k for k in lags if k <= cap] or [1], [w for w in rolls if w <= cap] or [min(3, cap)]


EVENT_WORDS = re.compile(r"(?i)^(1|true|yes|y|event|dead|death|died|deceased|fail|failed|failure|churn|churned|left|"
                         r"relapse|recurred|사망|이탈|고장|발생|재발|해지|예|있음)$")


def _survival_spec(ds: dict, algo: dict, df: pd.DataFrame, cols: list[str], payload: dict) -> Spec:
    """생존분석: target = 시간(사건까지 또는 관찰 끝까지), group = 사건 여부 열, features = 그룹(KM, 0~1개) 또는 공변량(Cox)."""
    target, event_col = payload.get("target"), payload.get("group") or None
    features = [f for f in payload.get("features") or [] if f not in (target, event_col)]
    if target not in cols:
        raise SpecError("생존시간(사건까지 걸린 시간) 열을 선택해 주세요.")
    if not event_col or event_col not in cols or event_col == target:
        raise SpecError("사건 여부 열을 선택해 주세요 (사건이 일어났으면 1, 관찰이 끝날 때까지 없었으면 0인 열).")
    if datasets.column_kind(df[target]) != "numeric":
        raise SpecError(f"생존시간 열은 수치형이어야 합니다. '{target}'은 수치형이 아닙니다.")
    if missing := [f for f in features if f not in cols]:
        raise SpecError(f"없는 열이 있습니다: {', '.join(missing)}")
    warnings: list[str] = []
    d = df[[target, event_col] + features].dropna()
    if len(d) < len(df):
        warnings.append(f"사용하는 열 중 빈 값이 있는 {len(df) - len(d):,}행을 빼고 {len(d):,}행으로 분석합니다.")
    if (d[target] < 0).any():
        raise SpecError(f"생존시간 '{target}'에 음수가 있습니다. 시작 시점부터 잰 시간(0 이상)이어야 합니다.")
    ev = d[event_col]
    hp = resolve_hyperparams(algo, "survival", payload.get("hyperparams"))
    if datasets.column_kind(ev) in ("numeric", "boolean"):
        vals = set(ev.astype(float).unique())
        if not vals <= {0.0, 1.0}:
            raise SpecError(f"사건 여부 열 '{event_col}'은(는) 0(중도절단)과 1(사건)만 있어야 합니다 (현재 값: {sorted(vals)[:5]}). "
                            "예: R lung 데이터의 status(1·2)는 2를 1로 바꿔 주세요.")
        hp["event_value"] = None
        events = ev.astype(float) == 1
    else:
        levels = sorted(ev.astype(str).unique())
        hits = [v for v in levels if EVENT_WORDS.match(v.strip())]
        if len(levels) != 2 or len(hits) != 1:
            raise SpecError(f"사건 여부 열 '{event_col}'의 값으로 사건을 알 수 없습니다. 사건이면 1, 아니면 0인 열로 바꿔 주세요 "
                            "(값이 두 가지이고 그중 하나가 '사망·이탈·고장·event·yes' 같은 말이면 자동으로 알아봅니다).")
        hp["event_value"] = hits[0]
        events = ev.astype(str) == hits[0]
        warnings.append(f"사건 여부: '{event_col}' 값이 '{hits[0]}'인 행을 사건으로, 나머지를 중도절단으로 봅니다.")
    n_ev = int(events.sum())
    if len(d) < 10 or n_ev < 3:
        raise SpecError(f"분석 행이 {len(d)}개, 사건이 {n_ev}건뿐입니다. 행 10개·사건 3건 이상이 필요합니다.")
    if algo.get("max_rows") and len(d) > algo["max_rows"]:
        raise SpecError(f"{algo['name']}은(는) {algo['max_rows']:,}행 이하에만 쓸 수 있습니다 (현재 {len(d):,}행).")
    num_features = [f for f in features if datasets.column_kind(df[f]) in ("numeric", "boolean")]
    if algo["id"] == "kaplan_meier":
        if len(features) > 1:
            raise SpecError("카플란-마이어는 그룹을 나눌 열을 하나만 고를 수 있습니다 (없으면 전체 곡선 하나). 여러 변수는 Cox 회귀를 쓰세요.")
        if features and (k := d[features[0]].nunique()) > 10:
            raise SpecError(f"그룹 열 '{features[0]}'의 값이 {k}종류입니다. 10종류 이하인 범주형 열을 고르세요 (연속형 변수는 Cox 회귀로).")
        if features and k < 2:
            raise SpecError(f"그룹 열 '{features[0]}'의 값이 한 종류뿐이라 비교할 수 없습니다.")
        return Spec(ds, algo, "survival", target, features, event_col, hp, 0.2, 42, warnings, 0, [])
    if not features:
        raise SpecError("Cox 회귀에 넣을 설명 변수를 하나 이상 고르세요.")
    p = len(num_features)
    for f in features:
        k = d[f].nunique()
        if k <= 1:
            raise SpecError(f"'{f}' 열의 값이 한 종류뿐이라 모형에 넣을 수 없습니다. 이 변수를 빼세요.")
        if f not in num_features:
            if k > 30:
                raise SpecError(f"범주형 변수 '{f}'의 값이 {k}종류로 너무 많습니다 (30 이하). ID·자유 입력 열은 빼세요.")
            p += k - 1
    if n_ev < 2 * p:
        raise SpecError(f"사건 {n_ev}건에 비해 계수가 {p}개로 너무 많습니다 (사건이 계수의 2배 이상 필요). 변수를 줄이세요.")
    if n_ev < 10 * p:
        warnings.append(f"사건 {n_ev}건에 계수 {p}개 — 계수 하나당 사건 10건 이상이 권장됩니다. 계수가 불안정할 수 있습니다.")
    return Spec(ds, algo, "survival", target, features, event_col, hp, 0.2, 42, warnings, 0, num_features)


MAX_REC_ITEMS = 5000  # 상품×상품 표를 메모리에 만드는 모델(아이템 협업 필터링·연관 규칙·EASE 등)의 상품 수 상한


def _recommend_spec(ds: dict, algo: dict, df: pd.DataFrame, cols: list[str], payload: dict) -> Spec:
    """추천: target = 상품 열, group = 사용자 열, features = 시간 열(선택, 0~1개 -- 마지막 구매를 검증에 씀)."""
    item, user = payload.get("target"), payload.get("group") or None
    if item not in cols:
        raise SpecError("추천할 상품(아이템) 열을 선택해 주세요.")
    if not user or user not in cols or user == item:
        raise SpecError("사용자 열을 선택해 주세요 (고객 ID처럼 누가 샀는지 나타내는 열, 상품 열과 달라야 합니다).")
    features = list(dict.fromkeys(f for f in payload.get("features") or [] if f not in (item, user)))
    if missing := [f for f in features if f not in cols]:
        raise SpecError(f"없는 열이 있습니다: {', '.join(missing)}")
    if algo.get("rating"):
        return _rating_spec(ds, algo, df, payload, item, user, features)
    if len(features) > 1:
        raise SpecError("시간 열은 하나만 고를 수 있습니다 (구매 일시처럼 순서를 나타내는 열).")
    if algo.get("needs_time") and not features:
        raise SpecError(f"{algo['name']}은(는) 구매 순서로 학습해 시간 열(구매 일시)이 필요합니다. 피처 자리에서 시간 열을 고르세요.")
    try:
        test_size = float(payload.get("test_size", 0.2))
        seed = int(payload.get("seed", 42))
    except (TypeError, ValueError):
        raise SpecError("검증 비율과 랜덤 시드는 숫자여야 합니다.") from None
    if not features and not 0.1 <= test_size <= 0.5:  # 숨길 비율은 시간 열이 없을 때만 씀
        raise SpecError("숨길 비율은 0.1 ~ 0.5 사이여야 합니다.")
    if not 0 <= seed < 2**31:
        raise SpecError("랜덤 시드는 0 이상 2147483647 이하의 정수여야 합니다.")
    warnings: list[str] = []
    d = df[[user, item] + features].dropna()
    if len(d) < len(df):
        warnings.append(f"사용하는 열 중 빈 값이 있는 {len(df) - len(d):,}행을 빼고 {len(d):,}건으로 분석합니다.")
    if algo.get("max_rows") and len(d) > algo["max_rows"]:
        raise SpecError(f"{algo['name']}은(는) {algo['max_rows']:,}건 이하에만 쓸 수 있습니다 (현재 {len(d):,}건).")
    if features:
        t = d[features[0]]
        if pd.api.types.is_numeric_dtype(t):
            if not re.search(r"(?i)(date|time|day|week|month|year|order|seq|step|session|일|시간|시각|주|월|연도|순서|회차)", features[0]):
                warnings.append(f"숫자 열 '{features[0]}'을(를) 시간 순서로 씁니다 (값이 가장 큰 행을 마지막 구매로 봄). 시간·순서 열이 아니면 비워 두세요.")
        else:
            parsed = pd.to_datetime(t.astype(str), errors="coerce", format="mixed")
            if parsed.isna().mean() > 0.1:
                raise SpecError(f"시간 열 '{features[0]}'을(를) 날짜로 읽을 수 없습니다 (예: 2011-09-01 09:15). 구매 일시 열을 고르거나 비워 두세요.")
            t = parsed
        per_user = pd.Series(t.to_numpy()).groupby(d[user].astype(str).to_numpy()).nunique()
        n_eval = int((per_user >= 2).sum())
        if n_eval < 10:
            raise SpecError(f"구매 시점이 두 번 이상인 사용자가 {n_eval}명뿐이라 '마지막 구매 맞히기'로 검증할 수 없습니다 (10명 이상 필요). "
                            "시간 열을 비우면 무작위로 일부 상품을 숨겨 검증합니다.")
    else:
        per_user = d.groupby(d[user].astype(str))[item].nunique()
        n_eval = int((per_user >= 5).sum())
        if n_eval < 10:
            raise SpecError(f"상품을 5개 이상 산 사용자가 {n_eval}명뿐이라 검증할 수 없습니다 (10명 이상 필요).")
        warnings.append("시간 열이 없어 사용자마다 산 상품의 일부를 무작위로 숨겨 검증합니다. 같은 시기의 구매를 맞히는 셈이라 점수가 실제보다 높게 나오기 쉽습니다 — 구매 일시 열이 있으면 고르세요.")
    n_users, n_items = d[user].nunique(), d[item].nunique()
    hp = resolve_hyperparams(algo, "recommend", payload.get("hyperparams"))
    if n_items <= hp["k"]:
        raise SpecError(f"상품이 {n_items}개뿐이라 {hp['k']}개를 추천할 수 없습니다. 추천 개수(K)를 줄이세요.")
    if algo.get("needs_text"):
        names = d[item].astype(str)
        if datasets.column_kind(df[item]) == "numeric" or names.str.count(r"[^\W\d_]{2,}").mean() < 1:
            raise SpecError(f"{algo['name']}은(는) 상품 열이 이름·설명 같은 글이어야 합니다. '{item}'은(는) 단어가 거의 없는 ID 열입니다.")
    if algo["id"] in ("item_cf", "assoc_rules", "content_based", "ease", "rp3beta", "markov", "hybrid", "sasrec") and n_items > MAX_REC_ITEMS:
        raise SpecError(f"{algo['name']}은(는) 상품 {MAX_REC_ITEMS:,}개 이하에서만 쓸 수 있습니다 (현재 {n_items:,}개). "
                        "구매가 적은 상품을 빼거나 행렬 분해(ALS)를 쓰세요.")
    if n_items > 0.5 * len(d):
        warnings.append(f"상품 열 '{item}'의 값이 {n_items:,}종류로 기록 {len(d):,}건에 비해 너무 다양합니다. 상품 ID·이름 열이 맞는지 확인하세요.")
    if n_users > 0.8 * len(d):
        warnings.append(f"사용자 열 '{user}'의 값이 거의 행마다 달라 사용자별 기록이 거의 없습니다. 고객 ID 열이 맞는지 확인하세요.")
    return Spec(ds, algo, "recommend", item, features, user, hp, test_size, seed, warnings, 0, [])


def _rating_spec(ds: dict, algo: dict, df: pd.DataFrame, payload: dict, item: str, user: str, features: list[str]) -> Spec:
    """평점 예측: target = 상품 열, group = 사용자 열, features = [평점 열] (필수, 수치형)."""
    if len(features) != 1:
        raise SpecError("평점 열을 하나 고르세요 (사용자가 상품에 준 점수, 예: 1~5점).")
    rating = features[0]
    if datasets.column_kind(df[rating]) != "numeric":
        raise SpecError(f"평점 열 '{rating}'은(는) 숫자여야 합니다.")
    try:
        test_size = float(payload.get("test_size", 0.2))
        seed = int(payload.get("seed", 42))
    except (TypeError, ValueError):
        raise SpecError("검증 비율과 랜덤 시드는 숫자여야 합니다.") from None
    if not 0.1 <= test_size <= 0.5:
        raise SpecError("숨길 비율은 0.1 ~ 0.5 사이여야 합니다.")
    if not 0 <= seed < 2**31:
        raise SpecError("랜덤 시드는 0 이상 2147483647 이하의 정수여야 합니다.")
    warnings: list[str] = []
    d = df[[user, item, rating]].dropna()
    if len(d) < len(df):
        warnings.append(f"사용하는 열 중 빈 값이 있는 {len(df) - len(d):,}행을 빼고 {len(d):,}건으로 분석합니다.")
    if algo.get("max_rows") and len(d) > algo["max_rows"]:
        raise SpecError(f"{algo['name']}은(는) {algo['max_rows']:,}건 이하에만 쓸 수 있습니다 (현재 {len(d):,}건).")
    if len(d) < 50:
        raise SpecError(f"평점이 {len(d)}건뿐입니다. 50건 이상 필요합니다.")
    if d[rating].nunique() < 2:
        raise SpecError(f"평점 열 '{rating}'의 값이 한 가지뿐입니다.")
    if d[user].nunique() > 0.8 * len(d):
        warnings.append(f"사용자 열 '{user}'의 값이 거의 행마다 달라 사용자별 평점이 거의 없습니다. 고객 ID 열이 맞는지 확인하세요.")
    if d.duplicated([user, item]).any():
        warnings.append("같은 사용자가 같은 상품에 평점을 여러 번 준 행이 있습니다. 평균 하나로 합쳐 씁니다 (학습·검증에 나뉘어 답이 새지 않게).")
    if algo["id"] == "knn_baseline" and d[item].nunique() > 3000:  # 상품×상품 표를 여러 개 만듦
        raise SpecError(f"{algo['name']}은(는) 상품 3,000개 이하에서만 쓸 수 있습니다 (현재 {d[item].nunique():,}개). "
                        "평점 행렬 분해(SVD)를 쓰세요.")
    hp = resolve_hyperparams(algo, "recommend", payload.get("hyperparams"))
    return Spec(ds, algo, "recommend", item, features, user, hp, test_size, seed, warnings, 0, [])


def _season_fits(algo: dict, hp: dict, n_train: int, s: int) -> bool:
    """계절 주기 s로 맞출 만큼 학습 구간이 충분한지 (두 주기 이상, ARIMA는 차분 후 남는 시점이 차수보다 충분히 많은지)."""
    if n_train < 2 * s + 2:
        return False
    if algo["id"] == "arima":
        return n_train - hp["d"] - hp["D"] * s > hp["p"] + hp["q"] + (hp["P"] + hp["Q"]) * s + 2
    if algo["id"] == "sarimax":  # 영향 변수·연간 항은 아직 모르므로 넉넉히
        return n_train - hp["d"] - hp["D"] * s > hp["p"] + hp["q"] + (hp["P"] + hp["Q"]) * s + 12
    return True


MAX_ENCODED = 500  # 원-핫 후 열 수 상한 (조밀 행렬 · 전체 SVD 메모리)


def _check_reduction(algo: dict, df: pd.DataFrame, features: list[str], num_features: list[str], hp: dict, n: int) -> list[str]:
    """차원축소: 줄일 차원 수·퍼플렉서티가 데이터 크기에 맞는지 (Python·R 둘 다 실패하는 설정을 미리 막음). 경고 목록을 돌려준다."""
    import numpy as np

    warnings: list[str] = []
    cats = [f for f in features if f not in num_features]
    levels = {f: sorted(df[f].dropna().astype(str).unique()) for f in cats}
    p = len(num_features) + sum(len(v) for v in levels.values())  # 원-핫 후 열 수
    if p > MAX_ENCODED:
        raise SpecError(f"원-핫 후 열이 {p:,}개로 너무 많습니다 ({MAX_ENCODED}개 이하). 값의 종류가 많은 범주형 피처(자유 입력·ID 등)를 빼세요.")
    # 원-핫 열 이름('열_값')이 수치형 열 이름이나 서로 겹치면 결과 열 이름이 충돌한다
    names = list(num_features) + [f"{f}_{v}" for f, vs in levels.items() for v in vs]
    if len(set(names)) < len(names):
        clash = sorted({c for c in cats if any(f"{c}_{v}" in num_features for v in levels[c])} or set(cats))
        raise SpecError(f"범주형 피처({', '.join(clash)})를 원-핫으로 바꾼 열 이름이 다른 피처 이름과 겹칩니다. 해당 피처 중 하나를 빼거나 열 이름을 바꿔 주세요.")
    # 줄인 차원 열(PC1 등)이 원래 데이터에 이미 있으면 결과 파일에서 덮어씀
    prefix = {"pca": "PC", "factor_analysis": "Factor", "tsne": "tSNE", "ica": "IC", "nmf": "NMF"}[algo["id"]]
    k = hp.get("n_factors") or hp.get("n_components") or 2
    taken = [c for c in (f"{prefix}{j + 1}" for j in range(k)) if c in df.columns]
    if taken:
        warnings.append(f"데이터에 이미 있는 열 {', '.join(taken)}은(는) 결과 파일에서 새 값으로 덮어씁니다.")
    num = df[num_features].apply(pd.to_numeric, errors="coerce").astype(float) if num_features else pd.DataFrame(index=df.index)
    varying = int((num.nunique() > 1).sum()) + sum(len(v) >= 2 for v in levels.values())
    if algo["id"] == "factor_analysis":
        k = hp["n_factors"]
        if p < 3:
            raise SpecError(f"요인분석에는 수치형 피처가 3개 이상 필요합니다 (현재 {p}개).")
        if (p - k) ** 2 < p + k:  # 자유도 < 0 → 추정 불가
            kmax = max(k for k in range(1, p) if (p - k) ** 2 >= p + k)
            raise SpecError(f"변수 {p}개로는 요인을 최대 {kmax}개까지 찾을 수 있습니다 (현재 {k}개). 요인 수를 줄이거나 변수를 늘리세요.")
        if n <= p:
            raise SpecError(f"요인분석은 행 수가 변수 수보다 많아야 합니다 (행 {n}개, 변수 {p}개). 변수의 5배 이상의 행을 권장합니다.")
        # 상관행렬이 특이(완전히 같은·비례하는 변수)하면 두 언어 모두 계산할 수 없다 → 같은 전처리로 미리 확인
        z = num.fillna(num.median())
        corr = np.corrcoef(((z - z.mean()) / z.std(ddof=0)).to_numpy(), rowvar=False)
        if not np.isfinite(corr).all() or np.linalg.matrix_rank(corr) < p or np.linalg.cond(corr) > 1e12:
            c = pd.DataFrame(corr, index=num_features, columns=num_features).abs()
            pairs = [f"{a}·{b}" for i, a in enumerate(num_features) for b in num_features[i + 1:] if c.loc[a, b] > 0.9999]
            raise SpecError("변수들이 서로 완전히 겹쳐(같거나 다른 변수들의 합으로 정확히 표현됨) 상관행렬의 역행렬을 구할 수 없습니다"
                            + (f": {', '.join(pairs[:5])}" if pairs else "") + ". 중복 변수를 빼 주세요.")
        if n < 5 * p:
            warnings.append(f"행({n})이 변수 수({p})의 5배보다 적어 요인 추정이 불안정할 수 있습니다.")
        return warnings
    if p < 2:
        raise SpecError(f"{algo['name']}에는 원-핫 후 2개 이상의 열이 필요합니다 (현재 {p}개). 피처를 더 고르세요.")
    if varying == 0:
        raise SpecError("선택한 피처가 모두 값이 하나뿐이라 줄일 정보가 없습니다.")
    if algo["id"] in ("pca", "ica", "nmf") and hp["n_components"] > min(p, n - 1):
        kmax = min(p, n - 1)
        what = {"pca": "주성분", "ica": "독립성분", "nmf": "NMF 성분"}[algo["id"]]
        raise SpecError(f"{what}은 최대 {kmax}개까지 만들 수 있습니다 (변수 {p}개, 행 {n}개 → 현재 {hp['n_components']}개).")
    if algo["id"] == "nmf":
        neg = [f for f in num_features if (num[f] < 0).any()]
        if neg:
            raise SpecError(f"NMF는 음수가 없는 데이터에만 쓸 수 있습니다. 음수가 있는 피처: {', '.join(neg[:10])}. 이 피처를 빼거나 PCA·ICA를 쓰세요.")
    if algo["id"] == "tsne" and 3 * hp["perplexity"] >= n - 1:
        if n < 17:
            raise SpecError(f"t-SNE에는 행이 17개 이상 필요합니다 (퍼플렉서티 최솟값 5 기준, 현재 {n}행).")
        raise SpecError(f"퍼플렉서티({hp['perplexity']})는 (행 수 − 1)의 1/3보다 작아야 합니다. "
                        f"행이 {n}개이므로 {(n - 2) // 3} 이하로 줄이세요.")
    return warnings


SCALED = {"svm", "knn", "linear_model", "mlp", "torch_mlp", "tabnet"}  # 수치형 피처를 표준화하는 모델 (거리·여백·계수·경사 기반)
PERMUTATION = {"svm", "knn", "naive_bayes", "mlp", "torch_mlp", "tabnet"}  # 자체 변수 중요도가 없어 순열 중요도를 쓰는 모델
COEF = {"linear_model"}  # 계수 절댓값을 변수 중요도로 쓰는 모델


def _packages(spec: Spec) -> tuple[str, list[str]]:
    a = spec.algo["id"]
    if a == "ttest":
        return "pandas numpy scipy matplotlib", []
    if a in ("ols", "logit"):
        r = ["sandwich"] if spec.hyperparams.get("cov_type", "nonrobust") != "nonrobust" else []
        return "pandas numpy scikit-learn statsmodels matplotlib", r
    if a in ("anova", "mannwhitney"):
        return "pandas numpy scipy statsmodels matplotlib", []
    if spec.algo["template"] == "cluster":
        return "pandas numpy scipy scikit-learn", {"dbscan": ["dbscan"], "lof": ["dbscan"], "gmm": ["mclust"],
                                                   "isolation_forest": ["isotree"],
                                                   "mahalanobis": ["robustbase"] if spec.hyperparams.get("robust", True) else []}.get(a, []) + ([] if spec.task == "anomaly" else ["cluster"])
    if spec.algo["template"] == "reduce":
        return "pandas numpy scipy scikit-learn", ({"tsne": ["Rtsne"], "ica": ["fastICA"]}.get(a, [])) + (["cluster"] if spec.target else [])
    if spec.algo["template"] == "select":
        return "pandas numpy scipy scikit-learn", ["glmnet"] + (["ranger"] if a == "permutation_select" else [])
    if spec.algo["template"] == "timeseries":
        return "pandas numpy scipy statsmodels" + (" prophet" if a == "prophet" else ""), ["prophet"] if a == "prophet" else []
    if spec.algo["template"] == "ts_anomaly":
        return "pandas numpy statsmodels", []
    if spec.algo["template"] == "demand":
        return "pandas numpy scipy statsmodels" + (" lightgbm" if a == "lgbm_demand" else ""), ["lightgbm"] if a == "lgbm_demand" else []
    if spec.algo["template"] == "survival":
        return "pandas numpy scipy statsmodels", ["survival"]
    if spec.algo["template"] == "panel":
        return "pandas numpy" + (" lightgbm" if a == "lgbm_global" else ""), ["lightgbm"] if a == "lgbm_global" else []
    if spec.algo["template"] in ("recommend", "rating"):
        py = "pandas numpy scipy" + (" scikit-learn" if a in ("content_based", "hybrid") else "") + (" torch" if a in ("sasrec", "lightgcn") else "")
        return py, ["Matrix"] if spec.algo["template"] == "recommend" or a == "knn_baseline" else []
    py = "pandas numpy scikit-learn matplotlib" + {"xgboost": " xgboost", "lightgbm": " lightgbm", "torch_mlp": " torch", "tabnet": " torch pytorch-tabnet"}.get(a, "")
    r = {"decision_tree": ["rpart"], "random_forest": ["ranger"], "xgboost": ["xgboost"], "lightgbm": ["lightgbm"],
         "svm": ["e1071"], "knn": ["kknn"], "linear_model": ["glmnet"], "extra_trees": ["ranger"], "gradient_boosting": ["gbm"],
         "adaboost": ["rpart", "adabag"], "naive_bayes": ["e1071"], "mlp": ["nnet"], "torch_mlp": [], "tabnet": []}[a]
    return py, r


def generate(spec: Spec, exp_no: int) -> dict[str, str]:
    pip_packages, r_packages = _packages(spec)
    ctx = {
        "exp_no": exp_no,
        "algo": spec.algo,
        "dataset_file": spec.dataset["file_name"],
        "encoding": spec.dataset["encoding"],
        "r_encoding": R_ENCODING.get(spec.dataset["encoding"], spec.dataset["encoding"]),
        "sep": spec.dataset["sep"],
        "target": spec.target,
        "features": spec.features,
        "group": spec.group,
        "num_features": spec.num_features or [],
        "task": spec.task,
        "task_label": TASK_LABEL[spec.task],
        "is_clf": spec.task == "classification",
        "hp": spec.hyperparams,
        "test_size": spec.test_size,
        "seed": spec.seed,
        "cv_folds": spec.cv_folds,
        "deep": spec.deep,
        "impute": spec.impute,
        "flag_cols": spec.flag_cols,
        "scaled": spec.algo["id"] in SCALED,
        "permutation": spec.algo["id"] in PERMUTATION,
        "coef": spec.algo["id"] in COEF,
        "progress": {"fit": 15 if spec.cv_folds else 20, "eval": 30 if spec.cv_folds else 70},
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "pip_packages": pip_packages,
        "r_packages": r_packages,
        "event_numeric": spec.hyperparams.get("event_value") is None,
        "event_value": spec.hyperparams.get("event_value"),
    }
    tpl = spec.algo["template"]
    return {
        "python": _env.get_template(f"python/{tpl}.py.j2").render(ctx),
        "r": _env.get_template(f"r/{tpl}.R.j2").render(ctx) if spec.algo.get("r_support", True) else r_unsupported(spec.algo),
    }


def r_unsupported(algo: dict) -> str:
    part_r = [x for x in load_registry()["algorithms"].values() if x.get("part") == algo.get("part") and x.get("r_support", True)]
    hint = (f"# R과 나란히 비교하려면 같은 파트의 다른 모델(예: {part_r[0]['name']})을 쓰세요.\n" if part_r
            else "# 이 파트의 R 코드는 다음 단계에서 추가할 예정입니다.\n")
    return f"# {algo['name']}은(는) Python 전용 모델이라 대응하는 R 코드가 없습니다.\n" + hint


TUNE_ITERS = (10, 20, 40)
# 탐색 방식: 목록 후보(무작위·격자·연속 절반 버리기) / 범위 탐색(Optuna: 준난수·TPE·가우시안 프로세스·CMA-ES)
TUNE_METHODS = ("random", "grid", "halving", "sobol", "tpe", "gp", "cmaes")
OPTUNA_METHODS = ("sobol", "tpe", "gp", "cmaes")
GRID_MAX = 500  # 격자 탐색 최대 조합 수
# 탐색 기준 점수 (모두 클수록 좋음 — 오차는 sklearn 관례대로 음수)
TUNE_SCORING = {
    "binary": ("roc_auc", "average_precision", "f1", "balanced_accuracy", "accuracy"),
    "multiclass": ("accuracy", "balanced_accuracy", "f1_macro"),
    "regression": ("r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"),
}


def tune_scoring(spec: Spec, requested: str | None = None) -> str:
    """탐색 기준 점수. 기본: 이진 분류 ROC-AUC, 다중 분류 정확도, 회귀 R². requested가 있으면 이 문제에 맞는지 확인."""
    if spec.task == "regression":
        kind = "regression"
    else:
        n_classes = datasets.read_dataset(spec.dataset)[spec.target].dropna().astype(str).nunique()
        kind = "binary" if n_classes == 2 else "multiclass"
    if not requested:
        return TUNE_SCORING[kind][0]
    if requested not in TUNE_SCORING[kind]:
        raise SpecError(f"'{requested}'은(는) 이 문제의 탐색 기준으로 쓸 수 없습니다. 가능한 기준: {', '.join(TUNE_SCORING[kind])}")
    return requested


def _zero_special(h: dict) -> bool:
    """'0 = 제한 없음/자동' 같은 특수값이 있는 하이퍼파라미터 — 범위 탐색에서도 후보 목록으로 (화면 ModelPanel.zeroSpecial과 같은 규칙)."""
    return 0 in (h.get("search") or []) and (h["type"] == "int" or bool(re.search(r"0\s?=", str(h.get("label", "")))))


OVERRIDE_LIST_MAX = 50


def tune_space(spec: Spec, search: dict, ranges: dict | None = None) -> dict:
    """범위 탐색(Optuna)용 공간: 수치는 후보 목록의 최소~최대(지금 값이 밖이면 넓힘, 10배 이상 차이면 로그 눈금),
    범주·'0 = 제한 없음/자동' 같은 특수값이 있는 정수는 후보 목록 그대로."""
    space = {}
    hps = {h["key"]: h for h in spec.algo["hyperparameters"]}
    for k, vals in search.items():
        h, cur = hps[k], spec.hyperparams.get(k)
        if ranges and k in ranges:  # 사용자가 정한 최소~최대 (첫 시험 = 현재 설정이 들어가도록 현재 값까지는 넓힘)
            lo, hi = ranges[k]
            if isinstance(cur, (int, float)) and not isinstance(cur, bool):
                lo, hi = min(lo, cur), max(hi, cur)
            kind = "int" if h["type"] == "int" else "float"
            space[k] = {"kind": kind, "low": int(lo) if kind == "int" else float(lo), "high": int(hi) if kind == "int" else float(hi),
                        "log": bool(lo > 0 and hi / lo >= 10)}
            continue
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
        zero_special = _zero_special(h)
        if not numeric or h["type"] not in ("int", "float") or zero_special:
            choices = list(vals) + ([cur] if cur is not None and cur not in vals else [])
            space[k] = {"kind": "cat", "choices": choices}
            continue
        lo, hi = min(vals), max(vals)
        if isinstance(cur, (int, float)) and not isinstance(cur, bool):
            lo, hi = min(lo, cur), max(hi, cur)
        if h.get("min") is not None:
            lo = max(lo, h["min"])
        if h.get("max") is not None:
            hi = min(hi, h["max"])
        kind = "int" if h["type"] == "int" else "float"
        space[k] = {"kind": kind, "low": int(lo) if kind == "int" else float(lo), "high": int(hi) if kind == "int" else float(hi),
                    "log": bool(lo > 0 and hi / lo >= 10)}
    return space


def search_space(spec: Spec) -> dict:
    """레지스트리의 search 후보 중 이 문제(task)에 쓰이고 허용 범위 안에 있는 값만."""
    space = {}
    for h in spec.algo["hyperparameters"]:
        if h["key"] not in spec.hyperparams or not h.get("search"):
            continue
        vals = [v for v in h["search"] if (h["type"] != "enum" or v in h["options"])
                and (h.get("min") is None or h["type"] == "enum" or v >= h["min"])
                and (h.get("max") is None or h["type"] == "enum" or v <= h["max"])]
        if len(vals) > 1:
            space[h["key"]] = vals
    return space


def apply_search_override(spec: Spec, space: dict, override: dict | None, method: str) -> tuple[dict, dict]:
    """사용자가 고친 탐색 범위. 목록 방식은 {키: [값…]}, 범위 방식(Optuna)은 수치 키에 {키: {"low", "high"}}도 받는다.
    값마다 제어판과 같은 검사(타입·허용 범위·선택지)를 거친다. 반환: (후보 목록, 범위 지정)."""
    if not override:
        return space, {}
    if not isinstance(override, dict):
        raise SpecError("탐색 범위는 {하이퍼파라미터: 값 목록 또는 범위} 형식이어야 합니다.")
    from .registry import resolve_hyperparams

    hps = {h["key"]: h for h in spec.algo["hyperparameters"]}

    def check(k, v):
        t = hps[k]["type"]
        if t in ("int", "float") and (isinstance(v, bool) or not isinstance(v, (int, float))):
            raise SpecError(f"탐색 범위 `{k}`: 숫자만 쓸 수 있습니다.")
        if t == "int" and float(v) != int(v):
            raise SpecError(f"탐색 범위 `{k}`: 정수만 쓸 수 있습니다.")
        if t == "bool" and not isinstance(v, bool):
            raise SpecError(f"탐색 범위 `{k}`: 참/거짓 값이어야 합니다.")
        try:
            return resolve_hyperparams(spec.algo, spec.task, {**spec.hyperparams, k: v})[k]
        except SpecError as e:
            raise SpecError(f"탐색 범위 `{k}`: {e}") from None

    space, ranges = dict(space), {}
    for k, o in override.items():
        if k not in space:
            raise SpecError(f"`{k}`은(는) 이 모델에서 탐색할 수 있는 하이퍼파라미터가 아닙니다.")
        if isinstance(o, dict):
            if method not in OPTUNA_METHODS:
                raise SpecError(f"`{k}`: 최소~최대 범위는 범위 탐색 방식(준난수·TPE·가우시안 프로세스·CMA-ES)에서만 쓸 수 있습니다.")
            if _zero_special(hps[k]) or hps[k]["type"] not in ("int", "float"):
                raise SpecError(f"`{k}`: 0 같은 특수값이 있거나 수치가 아니라 범위 대신 후보 목록으로 정하세요.")
            lo, hi = check(k, o.get("low")), check(k, o.get("high"))
            if not isinstance(lo, (int, float)) or isinstance(lo, bool) or not lo < hi:
                raise SpecError(f"탐색 범위 `{k}`: 최솟값이 최댓값보다 작은 숫자여야 합니다.")
            ranges[k] = (lo, hi)
        elif isinstance(o, list):
            if len(o) > OVERRIDE_LIST_MAX:
                raise SpecError(f"탐색 범위 `{k}`: 후보는 {OVERRIDE_LIST_MAX}개까지 넣을 수 있습니다.")
            vals = []
            for v in o:
                v = check(k, v)
                if v not in vals:
                    vals.append(v)
            if len(vals) < 2:
                raise SpecError(f"탐색 범위 `{k}`: 서로 다른 값을 2개 이상 넣으세요 (하나로 고정하려면 제어판에서 값을 정하고 탐색 목록에서 빼면 됩니다).")
            space[k] = vals
        else:
            raise SpecError(f"탐색 범위 `{k}`: 값 목록 또는 최소~최대여야 합니다.")
    return space, ranges


R_TUNE_MAX = 20  # R로 다시 평가할 후보 수 (Python 순위 상위 + 현재 설정)

R_SCORE = r"""score_of <- function(data, m, pred_of, proba_of) {
  truth <- data[[TARGET]]
  if (SCORING %in% c("roc_auc", "average_precision")) {
    pos <- proba_of(data, m)[, 2]; y <- as.integer(as.character(truth) == classes[2])
    if (SCORING == "roc_auc") { r <- rank(pos); return((sum(r[y == 1]) - sum(y) * (sum(y) + 1) / 2) / (sum(y) * sum(1 - y))) }
    o <- order(-pos); ps <- pos[o]; tp <- cumsum(y[o]); fp <- cumsum(1 - y[o])  # 평균 정밀도: 점수가 같은 행은 한 문턱으로 (scikit-learn과 같게)
    last <- c(which(diff(ps) != 0), length(ps)); tp <- tp[last]; fp <- fp[last]
    return(sum(diff(c(0, tp / sum(y))) * tp / (tp + fp)))
  }
  pred <- pred_of(data, m)
  if (is.numeric(truth) && !is.factor(truth)) {
    e <- truth - as.numeric(pred)
    return(switch(SCORING, r2 = 1 - sum(e^2) / sum((truth - mean(truth))^2),
                  neg_root_mean_squared_error = -sqrt(mean(e^2)), neg_mean_absolute_error = -mean(abs(e))))
  }
  p <- as.character(pred); t <- as.character(truth)
  f1_of <- function(k) { tp <- sum(p == k & t == k); if (tp == 0) 0 else 2 * tp / (2 * tp + sum(p == k & t != k) + sum(p != k & t == k)) }
  switch(SCORING, accuracy = mean(p == t), balanced_accuracy = mean(sapply(unique(t), function(k) mean(p[t == k] == k))),
         f1 = f1_of(classes[2]), f1_macro = mean(sapply(sort(union(unique(t), unique(p))), f1_of)))
}"""


def r_tune_candidates(tuning: dict) -> list[dict]:
    """R로 다시 평가할 후보: Python 순위 상위(학습 성공) + 현재 설정. 각 항목 {params, python}."""
    ok = [t for t in tuning.get("trials", []) if t.get("mean") is not None and (tuning.get("method") != "halving" or t.get("survived"))]
    top = ok[:R_TUNE_MAX]
    cur = next((t for t in tuning.get("trials", []) if t.get("current")), None)
    if cur is not None and cur not in top:
        top = top[:R_TUNE_MAX - 1] + [cur]
    return [{"params": t["params"], "python": t.get("mean"), "current": bool(t.get("current"))} for t in top]


def _r_tune_block(spec: Spec, params: dict) -> tuple[str, str]:
    """후보 값으로 그린 R 코드를 (앞부분, '4. 모델 학습'~평가 함수 부분)으로 나눔."""
    from dataclasses import replace

    from .registry import resolve_hyperparams

    START, MID = "# 4. 모델 학습", "# 5. 평가"
    ENDS = ("# 변수 중요도 (순열", 'cat("[테스트 성능]')
    hp = resolve_hyperparams(spec.algo, spec.task, {**spec.hyperparams, **params})
    r = generate(replace(spec, hyperparams=hp, cv_folds=0, deep=False), 0)["r"]
    a, b = r.index(START), r.index(MID)
    e = min(i for i in (r.find(x, b) for x in ENDS) if i > 0)
    return r[:a], r[a:e].rstrip()


def _r_code_only(block: str) -> str:
    """주석을 뺀 R 코드 (주석에만 값이 적힌 하이퍼파라미터는 모델에 영향이 없음)."""
    lines = (re.sub(r"""\s+#[^"']*$""", "", x).rstrip() for x in block.splitlines() if not x.lstrip().startswith("#"))
    return "\n".join(x for x in lines if x)


def r_tune_ignored(spec: Spec, candidates: list[dict]) -> dict:
    """R 버전이 쓰지 않는 하이퍼파라미터(값을 바꿔도 R 모델 코드가 같음)와, R에서 같은 모델이 되는 후보.
    r_same_as[i] = 앞쪽 후보 중 R 코드가 똑같은 첫 후보 번호 (없으면 None)."""
    try:
        codes = [_r_code_only(_r_tune_block(spec, c["params"])[1]) for c in candidates]
    except (ValueError, KeyError):
        return {"r_ignored": [], "r_same_as": [None] * len(candidates)}
    first: dict[str, int] = {}
    same_as = [first.setdefault(code, i) for i, code in enumerate(codes)]
    labels = {h["key"]: h.get("label", h["key"]) for h in spec.algo.get("hyperparameters", [])}
    ignored = []
    # 다른 값에 따라 쓰이는 값(예: penalty가 elasticnet일 때만 쓰는 l1_ratio)이 있어, 후보 여러 개(최대 5개)를 기준으로 삼아
    # 어느 기준에서도 값을 바꿔 R 코드가 달라지지 않을 때만 'R이 쓰지 않음'으로 봄
    for k in dict.fromkeys(k for c in candidates for k in c["params"]):
        checked, used = 0, False
        for bi, base in enumerate(c["params"] for c in candidates[:5]):
            alts = list({repr(v): v for c in candidates if (v := c["params"].get(k)) != base.get(k)}.values())[:3]
            try:
                if any(_r_code_only(_r_tune_block(spec, {**base, k: v})[1]) != codes[bi] for v in alts):
                    used = True
                    break
                checked += bool(alts)
            except (ValueError, KeyError):  # 이 값 조합이 규칙에 맞지 않으면 이 기준으로는 판단하지 않음
                continue
        if checked and not used:
            ignored.append({"key": k, "label": labels.get(k, k)})
    return {"r_ignored": ignored, "r_same_as": [None if s == i else s for i, s in enumerate(same_as)]}


def generate_r_tune(spec: Spec, candidates: list[dict], scoring: str, folds: int = 5) -> str:
    """Python이 시험한 후보를 R로 같은 교차검증 조각에서 다시 평가하는 코드. 후보마다 제어판과 똑같은 R 모델 코드를 쓴다
    (ml.R.j2를 후보 값으로 그린 뒤 '4. 모델 학습'~평가 함수 부분을 떼어 후보 함수로 감쌈)."""
    if spec.algo["template"] != "ml" or not spec.algo.get("r_support", True):
        raise SpecError("R 자동 탐색은 R 버전이 있는 머신러닝 모델에서만 쓸 수 있습니다.")
    if not candidates:
        raise SpecError("R로 다시 평가할 후보가 없습니다.")
    blocks, prefix = [], None
    for c in candidates:
        pre, blk = _r_tune_block(spec, c["params"])
        prefix = prefix if prefix is not None else pre
        blocks.append(blk)
    is_clf = spec.task == "classification"
    lines = [prefix.rstrip(), "",
             f"# ---- 자동 탐색 (R): Python이 시험한 후보 {len(candidates)}개를 같은 학습 데이터 {'층화 ' if is_clf else ''}교차검증으로 다시 평가 ----",
             "# 후보마다 아래 함수 안에 그 후보 값으로 쓴 모델 코드가 들어 있습니다 (제어판으로 만든 R 코드와 같은 내용).",
             f"SCORING <- {r_literal(scoring)}  # 클수록 좋은 점수 (오차는 음수)",
             f"TUNE_FOLDS <- {int(folds)}",
             "train_raw <- df[match(rownames(train), rownames(df)), ]  # 결측 대체 전 학습 행 (조각마다 다시 대체)",
             "set.seed(SEED)"]
    if is_clf:
        lines += ["tune_fold <- integer(nrow(train_raw))",
                  "for (cls in unique(as.character(train_raw[[TARGET]]))) {",
                  "  idx <- which(as.character(train_raw[[TARGET]]) == cls)",
                  "  tune_fold[idx] <- sample(rep(seq_len(TUNE_FOLDS), length.out = length(idx)))",
                  "}"]
    else:
        lines += ["tune_fold <- sample(rep(seq_len(TUNE_FOLDS), length.out = nrow(train_raw)))"]
    lines += ["# 헤르메스 앱의 [R로 다시 평가]에서는 Python 탐색과 같은 조각을 쓴다 (직접 실행 시 무시됨)",
              "SAME_FOLDS <- FALSE",
              'if (nzchar(Sys.getenv("HERMES_CV_FOLDS"))) {',
              '  f <- read.table(Sys.getenv("HERMES_CV_FOLDS"))',
              "  f2 <- f$V2[match(rownames(train_raw), as.character(f$V1))]",
              "  if (!anyNA(f2)) { tune_fold <- f2; SAME_FOLDS <- TRUE }  # 학습 행이 하나라도 안 맞으면 쓰지 않음 (R이 나눈 조각 그대로)",
              "}",
              R_SCORE,
              "tune_cv <- function(fit_model, pred_of, proba_of) {",
              "  sapply(sort(unique(tune_fold)), function(k) {",
              "    s <- prep(train_raw[tune_fold != k, ], train_raw[tune_fold == k, ])  # 결측 대체도 조각마다 학습 부분 기준으로",
              "    tryCatch(score_of(s$test, fit_model(s$train), pred_of, proba_of), error = function(e) NA_real_)",
              "  })",
              "}",
              "CANDIDATES <- list("]
    for i, (c, blk) in enumerate(zip(candidates, blocks)):
        desc = ", ".join(f"{k}={v}" for k, v in c["params"].items())
        lines += [f"  # 후보 {i + 1}{' (현재 설정)' if c.get('current') else ''}: {desc}",
                  "  function() {",
                  "    invisible(capture.output({",
                  *("      " + x if x.strip() else "" for x in blk.splitlines()),
                  "    }))",
                  '    tune_cv(fit_model, pred_of, if (exists("proba_of", inherits = FALSE)) proba_of else NULL)',
                  "  }" + ("," if i < len(candidates) - 1 else "")]
    lines += [")",
              "tune_scores <- lapply(seq_along(CANDIDATES), function(i) {",
              '  cat("[진행 ", 10 + (85 * (i - 1)) %/% length(CANDIDATES), "%] 후보 ", i, "/", length(CANDIDATES), "\\n", sep = ""); flush.console()',
              "  set.seed(SEED)",
              "  tryCatch(CANDIDATES[[i]](), error = function(e) {  # R에서 학습이 실패한 후보는 빼고 계속",
              '    cat("  후보 ", i, " 실패: ", conditionMessage(e), "\\n", sep = ""); rep(NA_real_, length(unique(tune_fold)))',
              "  })",
              "})",
              "tune_mean <- sapply(tune_scores, function(s) if (any(is.na(s))) NA else mean(s))",
              "tune_sd <- sapply(tune_scores, function(s) if (any(is.na(s))) NA else sd(s))",
              'cat("[자동 탐색 (R)] 교차검증 ", SCORING, "\\n", sep = "")',
              "print(round(data.frame(후보 = seq_along(tune_mean), 평균 = tune_mean, 표준편차 = tune_sd), 4))",
              'cat("R 기준 최적 후보: ", which.max(tune_mean), "\\n", sep = "")',
              'if (nzchar(Sys.getenv("HERMES_RESULT"))) {  # 헤르메스 앱에서 실행할 때만',
              '  num <- function(v) paste0("[", paste(ifelse(is.finite(v), format(v, digits = 15, scientific = NA), "null"), collapse = ","), "]")',
              '  folds <- paste0("[", paste(vapply(tune_scores, num, ""), collapse = ","), "]")',
              '  writeLines(paste0("{\\"tune_r\\":{\\"mean\\":", num(tune_mean), ",\\"sd\\":", num(tune_sd), ",\\"folds\\":", folds, ",\\"same_folds\\":", if (SAME_FOLDS) "true" else "false", "}}"),',
              '             Sys.getenv("HERMES_RESULT"), useBytes = TRUE)',
              "}"]
    return "\n".join(lines) + "\n"


def generate_tune(spec: Spec, n_iter: int, method: str = "random", prune: bool = False, scoring: str | None = None,
                  override: dict | None = None) -> str:
    if spec.algo["template"] != "ml":
        raise SpecError("자동 탐색은 머신러닝 모델에서만 쓸 수 있습니다. 통계 모델은 하이퍼파라미터보다 모형 설정(변수·링크 함수 등)이 중요합니다.")
    if n_iter not in TUNE_ITERS:
        raise SpecError(f"탐색 조합 수는 {', '.join(map(str, TUNE_ITERS))} 중 하나여야 합니다.")
    if method not in TUNE_METHODS:
        raise SpecError(f"알 수 없는 탐색 방식입니다: {method}")
    space = search_space(spec)
    if not space:
        raise SpecError(f"{spec.algo['name']}에는 탐색할 하이퍼파라미터가 없습니다.")
    space, ranges = apply_search_override(spec, space, override, method)
    if method == "grid":
        n_grid = 1
        for v in space.values():
            n_grid *= len(v)
        if n_grid > GRID_MAX:
            raise SpecError(f"격자 탐색 조합이 {n_grid:,}개로 너무 많습니다 (최대 {GRID_MAX}). 무작위·TPE처럼 일부만 시험하는 방식을 고르세요.")
    if method == "gp" and not components.installed("torch"):
        raise SpecError("가우시안 프로세스 방식은 PyTorch(선택 설치 구성요소)가 필요합니다. 신경망 › PyTorch MLP에서 설치한 뒤 쓰거나 TPE를 고르세요.")
    prune = bool(prune) and method in OPTUNA_METHODS
    folds = spec.cv_folds or 3
    if spec.task == "classification":
        n_min = datasets.read_dataset(spec.dataset)[spec.target].dropna().astype(str).value_counts().min()
        if n_min * (1 - spec.test_size) < folds:
            raise SpecError(f"가장 작은 클래스의 학습 행이 {folds}개보다 적어 {folds}겹 교차검증으로 탐색할 수 없습니다.")
    pip_packages, r_packages = _packages(spec)
    ctx = {
        "exp_no": 0, "algo": spec.algo, "dataset_file": spec.dataset["file_name"], "encoding": spec.dataset["encoding"],
        "r_encoding": R_ENCODING.get(spec.dataset["encoding"], spec.dataset["encoding"]), "sep": spec.dataset["sep"],
        "target": spec.target, "features": spec.features, "group": spec.group, "task": spec.task,
        "task_label": TASK_LABEL[spec.task], "is_clf": spec.task == "classification", "hp": spec.hyperparams,
        "test_size": spec.test_size, "seed": spec.seed, "cv_folds": 0, "scaled": spec.algo["id"] in SCALED,
        "permutation": spec.algo["id"] in PERMUTATION, "coef": spec.algo["id"] in COEF, "progress": {"fit": 5, "eval": 95},
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "pip_packages": pip_packages, "r_packages": r_packages,
        "search": space, "n_iter": n_iter, "folds": folds, "scoring": tune_scoring(spec, scoring), "grid_max": GRID_MAX,
        "method": method, "prune": prune, "space": tune_space(spec, space, ranges) if method in OPTUNA_METHODS else {},
        "impute": spec.impute, "flag_cols": spec.flag_cols,
    }
    return _env.get_template("python/tune.py.j2").render(ctx)


def r_result_footer(algo_id: str, task: str) -> str:
    """[R로 실행해 비교]할 때 R 코드 끝에 덧붙여 결과를 JSON으로 저장하는 코드 (사용자용 .R 파일에는 넣지 않음)."""
    ctx = {"algo": get_algorithm(algo_id), "is_clf": task == "classification"}
    return _env.get_template("r/_hermes_result.R.j2").render(ctx)
