"""실험 스펙 검증과 Python/R 코드 생성 (Jinja2 템플릿)."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from . import components, datasets, store
from .config import TEMPLATES_DIR
from .registry import SpecError, get_algorithm, resolve_hyperparams

TASK_LABEL = {"regression": "회귀", "classification": "분류", "test": "가설검정", "clustering": "군집", "anomaly": "이상치 탐지"}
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
    return Spec(ds, algo, task, target, features, group, hp, test_size, seed, warnings, cv_folds)


def _unsupervised_spec(ds: dict, algo: dict, df: pd.DataFrame, cols: list[str], payload: dict) -> Spec:
    """비지도학습(군집·이상치): 타겟 없이 피처만 쓴다. target은 선택 사항인 '정답 비교 열'(학습에는 안 씀)."""
    task = algo["tasks"][0]
    ref = payload.get("target") or ""
    if ref and ref not in cols:
        raise SpecError(f"정답 비교 열 '{ref}'이(가) 데이터에 없습니다.")
    features = [f for f in payload.get("features") or [] if f in cols and f != ref]
    if not features:
        raise SpecError("군집·이상치를 찾을 피처를 하나 이상 선택해 주세요.")
    warnings: list[str] = []
    empty = [f for f in features if df[f].notna().sum() == 0]
    if empty:
        features = [f for f in features if f not in empty]
        if not features:
            raise SpecError(f"선택한 피처가 모두 비어 있습니다 (값이 전부 결측): {', '.join(empty)}")
        warnings.append(f"값이 전부 비어 있는 피처는 뺐습니다: {', '.join(empty)}")
    # 수치형/범주형은 엔진이 pandas 기준으로 한 번 정해 Python·R 코드에 그대로 넣는다 (R의 T/F → 논리형 같은 자동 변환 차이 방지)
    num_features = [f for f in features if pd.api.types.is_numeric_dtype(df[f]) or pd.api.types.is_bool_dtype(df[f])]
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
        if task == "clustering" and levels > 50:
            warnings.append(f"정답 비교 열 '{ref}'의 값이 {levels}가지로 많습니다. 범주형 정답(품종·등급 등)일 때 비교가 의미 있습니다.")
    hp = resolve_hyperparams(algo, task, payload.get("hyperparams"))
    k = hp.get("n_clusters") or hp.get("n_components")
    if k and k >= n:
        raise SpecError(f"군집 수({k})가 행 수({n})보다 작아야 합니다.")
    distinct = len(df[features].drop_duplicates())
    if k and k > distinct:
        if algo["id"] in ("kmeans", "gmm"):
            raise SpecError(f"서로 다른 행이 {distinct}가지뿐이라 군집 {k}개를 만들 수 없습니다. 군집 수를 {distinct} 이하로 줄이세요.")
        warnings.append(f"서로 다른 행이 {distinct}가지뿐이라 군집 {k}개 중 일부는 같은 값끼리 억지로 나뉩니다.")
    if distinct < 0.7 * n:
        warnings.append(f"같은 값을 가진 행이 많습니다 (서로 다른 행 {distinct:,} / {n:,}). "
                        + ("거리가 0인 이웃이 많아 이상 점수가 같아지면 이상치가 하나도 표시되지 않을 수 있습니다."
                           if task == "anomaly" else "거리 기반 군집은 같은 값 묶음을 그대로 군집으로 볼 수 있습니다."))
    if algo["id"] == "gmm" and not num_features:
        warnings.append("피처가 모두 범주형(0/1)이라 가우시안 분포 가정이 맞지 않습니다. R(mclust)은 공분산을 추정하지 못해 실패할 수 있습니다.")
    if hp.get("n_neighbors") and hp["n_neighbors"] >= n:
        raise SpecError(f"이웃 수({hp['n_neighbors']})가 행 수({n})보다 작아야 합니다.")
    if len(features) > 1 and df[features].select_dtypes(exclude="number").shape[1] == len(features):
        warnings.append("피처가 모두 범주형입니다. 원-핫으로 바꿔 거리를 재므로 군집이 범주 조합대로 갈라지기 쉽습니다.")
    return Spec(ds, algo, task, ref, features, None, hp, 0.2, seed, warnings, 0, num_features)


SCALED = {"svm", "knn", "linear_model", "mlp", "torch_mlp"}  # 수치형 피처를 표준화하는 모델 (거리·여백·계수·경사 기반)
PERMUTATION = {"svm", "knn", "naive_bayes", "mlp", "torch_mlp"}  # 자체 변수 중요도가 없어 순열 중요도를 쓰는 모델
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
                                                   "isolation_forest": ["isotree"]}.get(a, []) + ([] if spec.task == "anomaly" else ["cluster"])
    py = "pandas numpy scikit-learn matplotlib" + {"xgboost": " xgboost", "lightgbm": " lightgbm", "torch_mlp": " torch"}.get(a, "")
    r = {"decision_tree": ["rpart"], "random_forest": ["ranger"], "xgboost": ["xgboost"], "lightgbm": ["lightgbm"],
         "svm": ["e1071"], "knn": ["kknn"], "linear_model": ["glmnet"], "extra_trees": ["ranger"], "gradient_boosting": ["gbm"],
         "adaboost": ["rpart", "adabag"], "naive_bayes": ["e1071"], "mlp": ["nnet"], "torch_mlp": []}[a]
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
        "scaled": spec.algo["id"] in SCALED,
        "permutation": spec.algo["id"] in PERMUTATION,
        "coef": spec.algo["id"] in COEF,
        "progress": {"fit": 15 if spec.cv_folds else 20, "eval": 30 if spec.cv_folds else 70},
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "pip_packages": pip_packages,
        "r_packages": r_packages,
    }
    tpl = spec.algo["template"]
    return {
        "python": _env.get_template(f"python/{tpl}.py.j2").render(ctx),
        "r": _env.get_template(f"r/{tpl}.R.j2").render(ctx) if spec.algo.get("r_support", True) else r_unsupported(spec.algo),
    }


def r_unsupported(algo: dict) -> str:
    return (f"# {algo['name']}은(는) Python 전용 모델이라 대응하는 R 코드가 없습니다.\n"
            "# R과 나란히 비교하려면 같은 파트의 다른 모델(예: 다층 퍼셉트론 MLP → R nnet)을 쓰세요.\n")


TUNE_ITERS = (10, 20, 40)


def tune_scoring(spec: Spec) -> str:
    """탐색 기준 점수 (클수록 좋음): 이진 분류 ROC-AUC, 다중 분류 정확도, 회귀 R²."""
    if spec.task == "regression":
        return "r2"
    n_classes = datasets.read_dataset(spec.dataset)[spec.target].dropna().astype(str).nunique()
    return "roc_auc" if n_classes == 2 else "accuracy"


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


def generate_tune(spec: Spec, n_iter: int) -> str:
    if spec.algo["template"] != "ml":
        raise SpecError("자동 탐색은 머신러닝 모델에서만 쓸 수 있습니다. 통계 모델은 하이퍼파라미터보다 모형 설정(변수·링크 함수 등)이 중요합니다.")
    if n_iter not in TUNE_ITERS:
        raise SpecError(f"탐색 조합 수는 {', '.join(map(str, TUNE_ITERS))} 중 하나여야 합니다.")
    space = search_space(spec)
    if not space:
        raise SpecError(f"{spec.algo['name']}에는 탐색할 하이퍼파라미터가 없습니다.")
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
        "search": space, "n_iter": n_iter, "folds": folds, "scoring": tune_scoring(spec),
    }
    return _env.get_template("python/tune.py.j2").render(ctx)


def r_result_footer(algo_id: str, task: str) -> str:
    """[R로 실행해 비교]할 때 R 코드 끝에 덧붙여 결과를 JSON으로 저장하는 코드 (사용자용 .R 파일에는 넣지 않음)."""
    ctx = {"algo": get_algorithm(algo_id), "is_clf": task == "classification"}
    return _env.get_template("r/_hermes_result.R.j2").render(ctx)
