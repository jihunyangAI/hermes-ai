"""데이터 탐색 그래프용 집계 (시각화 패널 '데이터 탐색' 탭).

원본 행을 통째로 보내지 않는다: 상자그림 통계 · 구간 개수 · 교차표 · 2,000점 표본처럼 그리기에 필요한 만큼만 만든다.
이 결과는 화면(로컬)에만 쓰이고 헤르메스(LLM)에는 보내지 않는다.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats  # noqa: F401 - 스피어만 상관 등이 쓰는 모듈을 미리 불러 둔다 (동시 요청이 처음 import할 때 경쟁으로 깨지는 것 방지)
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from statsmodels.nonparametric.smoothers_lowess import lowess

from .datasets import ID_NAME, column_kind, read_dataset
from .registry import SpecError

MAX_POINTS = 2000      # 산점도 표본 수
MAX_LEVELS = 12        # 범주형 축에 보여 줄 최대 범주 수 (나머지는 '기타')
OTHER = "기타"
SEED = 0


# ---------------------------------------------------------------- 공통 도구
def _f(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def is_categorical_target(s: pd.Series) -> bool:
    """타겟을 범주(분류)로 볼지: 수치형이 아니거나 서로 다른 값이 10개 이하."""
    return column_kind(s) != "numeric" or s.dropna().nunique() <= 10


def _numeric(s: pd.Series) -> bool:
    return column_kind(s) == "numeric"


def _levels(s: pd.Series, k: int = MAX_LEVELS) -> pd.Series:
    """범주형 값을 문자열로 바꾸고, 많이 나온 k-1개 밖의 값은 '기타'로 묶는다 (결측은 그대로 NaN)."""
    st = s.astype("string")
    vc = st.value_counts()
    if len(vc) > k:
        keep = set(vc.index[: k - 1])
        st = st.where(st.isna() | st.isin(keep), OTHER)
    return st


def _sort_levels(levels: list[str]) -> list[str]:
    """숫자처럼 보이는 범주(0, 1, 2 …)는 숫자 순, 나머지는 글자 순, '기타'는 맨 뒤."""
    def key(v: str):
        f = _f(v)
        return (v == OTHER, f is None, f if f is not None else 0.0, v)
    return sorted(levels, key=key)


def box_stats(x: pd.Series) -> dict | None:
    """Plotly 상자그림에 바로 넣을 수 있는 다섯 숫자 요약 (Tukey 울타리 1.5 IQR)."""
    x = pd.to_numeric(x, errors="coerce").dropna()
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return None
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = x[(x >= lo_f) & (x <= hi_f)]
    return {
        "n": int(len(x)), "q1": float(q1), "median": float(med), "q3": float(q3), "mean": float(x.mean()),
        "lowerfence": float(inside.min() if len(inside) else x.min()), "upperfence": float(inside.max() if len(inside) else x.max()),
        "outliers": int(((x < lo_f) | (x > hi_f)).sum()),
    }


def _sample_index(n: int, k: int = MAX_POINTS) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    return np.sort(np.random.default_rng(SEED).choice(n, k, replace=False))


def _lowess(x: np.ndarray, y: np.ndarray, points: int = 60) -> dict | None:
    """국소 회귀(LOWESS) 추세선 — 곡선 관계도 보이게. 점이 적거나 x가 한 값뿐이면 생략."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10 or np.unique(x).size < 3:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = lowess(y, x, frac=0.4, it=1, return_sorted=True)
    if len(fit) > points:
        fit = fit[np.linspace(0, len(fit) - 1, points).astype(int)]
    return {"x": [float(v) for v in fit[:, 0]], "y": [_f(v) for v in fit[:, 1]]}


# ---------------------------------------------------------------- 연관 강도 (0~1로 맞춘 한 가지 척도)
def _finite(s: pd.Series) -> pd.Series:
    """수치로 바꾸고 ±inf는 결측으로 (inf가 있으면 분산·상관이 NaN이 되어 JSON으로 못 보냄)"""
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def correlation_ratio(cats: pd.Series, values: pd.Series) -> float | None:
    """상관비 η: 범주가 수치의 분산을 얼마나 설명하는지의 제곱근 (0 = 무관, 1 = 범주가 값을 완전히 결정)."""
    d = pd.DataFrame({"c": cats.astype("string"), "v": _finite(values)}).dropna()
    k = d["c"].nunique()
    if len(d) <= k + 1 or k < 2:
        return None
    total = ((d["v"] - d["v"].mean()) ** 2).sum()
    if not np.isfinite(total) or total == 0:
        return None
    g = d.groupby("c")["v"]
    between = (g.count() * (g.mean() - d["v"].mean()) ** 2).sum()
    # 편향 보정(ω²): 범주가 많을수록 우연히 커지는 몫을 뺀다 — 편향 보정 크라메르 V와 같은 기준으로 비교되게
    msw = (total - between) / (len(d) - k)
    omega2 = max(0.0, (between - (k - 1) * msw) / (total + msw))
    return _f(np.sqrt(omega2))


def cramers_v(a: pd.Series, b: pd.Series) -> float | None:
    """크라메르 V (편향 보정, Bergsma 2013): 두 범주형 변수의 연관 강도 0~1."""
    d = pd.DataFrame({"a": a.astype("string"), "b": b.astype("string")}).dropna()
    if len(d) < 3:
        return None
    tab = pd.crosstab(d["a"], d["b"]).to_numpy(dtype=float)
    r, k = tab.shape
    if r < 2 or k < 2:
        return None
    n = tab.sum()
    exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / n
    chi2 = ((tab - exp) ** 2 / np.where(exp == 0, 1, exp)).sum()
    phi2 = chi2 / n
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    denom = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2c / denom)) if denom > 0 else None


def strength(a: pd.Series, b: pd.Series) -> tuple[float | None, str]:
    """두 열의 연관 강도와 쓴 방법: 수치-수치 |피어슨 r|, 수치-범주 상관비 η, 범주-범주 크라메르 V."""
    an, bn = _numeric(a) and a.nunique() > 2, _numeric(b) and b.nunique() > 2
    if an and bn:
        d = pd.DataFrame({"a": _finite(a), "b": _finite(b)}).dropna()
        if len(d) < 3 or d["a"].std() == 0 or d["b"].std() == 0:
            return None, "|r|"
        r = _f(abs(d["a"].corr(d["b"])))
        return r, "|r|"
    if an:
        return correlation_ratio(_levels(b, 50), a), "η"
    if bn:
        return correlation_ratio(_levels(a, 50), b), "η"
    return cramers_v(_levels(a, 50), _levels(b, 50)), "V"


def _usable_columns(df: pd.DataFrame, exclude: set[str]) -> list[str]:
    n = len(df)
    out = []
    for c in df.columns:
        s = df[c]
        if c in exclude or s.dropna().nunique() < 2:
            continue
        nunique = s.nunique()
        if ID_NAME.search(str(c)) or (not _numeric(s) and nunique == n and n > 20):
            continue  # ID 같은 열 (모든 값이 다른 문자열)
        if not _numeric(s) and nunique > max(50, 0.5 * n):
            continue  # 자유 텍스트에 가까운 열
        out.append(str(c))
    return out


def association(df: pd.DataFrame, target: str) -> dict:
    """모든 변수와 타겟의 연관 강도 순위 (+ 상호정보량). 표본 최대 5,000행."""
    if target not in df.columns:
        raise SpecError(f"타겟 열 '{target}'이 없습니다.")
    idx = _sample_index(len(df), 5000)
    d = df.iloc[idx]
    y = d[target]
    cat_target = is_categorical_target(y)
    rows = []
    for c in _usable_columns(d, {target}):
        val, method = strength(d[c], y)
        if val is None or not np.isfinite(val):
            continue
        rows.append({"feature": c, "value": round(val, 4), "method": method, "kind": column_kind(d[c]), "mi": None})
    # 상호정보량: 선형이 아닌 관계도 잡는다 (연관 강도와 순위가 크게 다르면 비선형 관계 신호)
    try:
        feats = [r["feature"] for r in rows]
        if feats:
            X = pd.DataFrame(index=d.index)
            discrete = []
            for c in feats:
                s = d[c]
                if _numeric(s) and s.nunique() > 10:
                    X[c] = _finite(s)
                    X[c] = X[c].fillna(X[c].median())
                    discrete.append(False)
                elif _numeric(s):
                    X[c] = pd.factorize(s)[0]  # 결측은 -1이라는 별도 수준
                    discrete.append(True)
                else:
                    X[c] = pd.factorize(_levels(s, 50).fillna("(결측)"))[0]
                    discrete.append(True)
            ok = y.notna()
            if ok.sum() >= 10:
                yy = pd.factorize(y[ok].astype("string"))[0] if cat_target else pd.to_numeric(y[ok], errors="coerce")
                fn = mutual_info_classif if cat_target else mutual_info_regression
                mi = fn(X[ok].to_numpy(dtype=float), np.asarray(yy), discrete_features=np.array(discrete), random_state=SEED)
                for r, v in zip(rows, mi):
                    r["mi"] = round(float(v), 4)
    except Exception:  # noqa: BLE001 - 상호정보량은 보조 정보라 실패해도 순위는 그대로 보여 준다
        pass
    rows.sort(key=lambda r: -r["value"])
    return {"target": target, "target_type": "categorical" if cat_target else "numeric", "rows": rows, "n_used": int(len(d))}


# ---------------------------------------------------------------- 한 변수 × 타겟
def relation(df: pd.DataFrame, x: str, target: str) -> dict:
    for c in (x, target):
        if c not in df.columns:
            raise SpecError(f"열 '{c}'이 없습니다.")
    if x == target:
        raise SpecError("변수와 타겟이 같습니다.")
    sx, sy = df[x], df[target]
    cat_y = is_categorical_target(sy)
    num_x = _numeric(sx) and sx.nunique() > 10
    val, method = strength(sx, sy)
    out: dict = {"x": x, "target": target, "strength": _f(val), "method": method}

    if cat_y and num_x:
        # 클래스별 분포: 상자그림 통계 + 같은 구간으로 센 히스토그램(비율)
        ylev = _levels(sy)
        levels = _sort_levels([v for v in ylev.dropna().unique()])
        xs = pd.to_numeric(sx, errors="coerce")
        fin = xs[np.isfinite(xs)].dropna()
        edges = np.histogram_bin_edges(fin, bins=30) if len(fin) else np.array([0.0, 1.0])
        groups = []
        for lv in levels:
            v = xs[(ylev == lv) & xs.notna()]
            v = v[np.isfinite(v)]
            counts, _ = np.histogram(v, bins=edges)
            groups.append({"level": lv, "box": box_stats(v), "density": (counts / max(1, len(v))).round(5).tolist(), "n": int(len(v))})
        out.update(kind="num_by_class", edges=[float(e) for e in edges], groups=groups)
    elif cat_y:
        # 범주 × 클래스 교차표 (개수)
        xl, yl = _levels(sx), _levels(sy)
        d = pd.DataFrame({"x": xl.fillna("(결측)"), "y": yl}).dropna(subset=["y"])
        tab = pd.crosstab(d["x"], d["y"])
        xs_ = _sort_levels(list(tab.index))
        ys_ = _sort_levels(list(tab.columns))
        tab = tab.loc[xs_, ys_]
        out.update(kind="cat_by_class", x_levels=xs_, y_levels=ys_, counts=tab.to_numpy().astype(int).tolist())
    elif num_x:
        d = pd.DataFrame({"x": pd.to_numeric(sx, errors="coerce"), "y": pd.to_numeric(sy, errors="coerce")}).dropna()
        d = d[np.isfinite(d["x"]) & np.isfinite(d["y"])]
        idx = _sample_index(len(d))
        ds = d.iloc[idx]
        spearman = _f(d["x"].corr(d["y"], method="spearman")) if len(d) > 2 else None
        out.update(kind="num_num", points={"x": ds["x"].round(6).tolist(), "y": ds["y"].round(6).tolist()}, n=int(len(d)),
                   trend=_lowess(ds["x"].to_numpy(float), ds["y"].to_numpy(float)),
                   pearson=_f(d["x"].corr(d["y"])) if len(d) > 2 else None, spearman=spearman)
    else:
        xl = _levels(sx).fillna("(결측)")
        ys = pd.to_numeric(sy, errors="coerce")
        levels = _sort_levels(list(xl.unique()))
        groups = [{"level": lv, "box": box_stats(ys[xl == lv])} for lv in levels]
        out.update(kind="target_by_cat", groups=[g for g in groups if g["box"]])
    return out


# ---------------------------------------------------------------- 두 변수 산점도 (+ 색)
def pair(df: pd.DataFrame, x: str, y: str, color: str | None) -> dict:
    for c in (x, y, color):
        if c and c not in df.columns:
            raise SpecError(f"열 '{c}'이 없습니다.")
    if not (_numeric(df[x]) and _numeric(df[y])):
        raise SpecError("산점도는 두 수치형 열로만 그릴 수 있습니다.")
    if x == y:
        raise SpecError("가로축과 세로축에 서로 다른 열을 고르세요.")
    cols = [x, y] + ([color] if color and color not in (x, y) else [])
    d = df[cols].copy()
    d[x], d[y] = pd.to_numeric(d[x], errors="coerce"), pd.to_numeric(d[y], errors="coerce")
    d = d.dropna(subset=[x, y])
    d = d[np.isfinite(d[x]) & np.isfinite(d[y])]
    ds = d.iloc[_sample_index(len(d))]
    out: dict = {"x": x, "y": y, "n": int(len(d)), "sampled": bool(len(d) > MAX_POINTS),
                 "points": {"x": ds[x].round(6).tolist(), "y": ds[y].round(6).tolist()},
                 "trend": _lowess(ds[x].to_numpy(float), ds[y].to_numpy(float)),
                 "pearson": _f(d[x].corr(d[y])) if len(d) > 2 else None}
    if color:
        cs = ds[color]  # color가 x나 y와 같아도 그 열이 ds에 있다
        if _numeric(cs) and cs.nunique() > 10:
            out["color"] = {"name": color, "type": "numeric", "values": [_f(v) for v in pd.to_numeric(cs, errors="coerce")]}
        else:
            lv = _levels(cs, 9).fillna("(결측)")
            out["color"] = {"name": color, "type": "categorical", "values": lv.tolist(), "levels": _sort_levels(list(lv.unique()))}
    return out


# ---------------------------------------------------------------- 날짜 열 추세
DATE_LIKE = r"(?:^|\D)(?:(?:1[89]|2\d)\d{2}[-/.]\s?\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.](?:1[89]|2\d)?\d{2}(?:\D|$))"


def _to_dt(s: pd.Series) -> pd.Series | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out = pd.to_datetime(s, errors="coerce", format="mixed")
            if not pd.api.types.is_datetime64_any_dtype(out):  # 시간대가 섞이면 object가 됨 → UTC로 맞춤
                out = pd.to_datetime(s, errors="coerce", format="mixed", utc=True)
        except (ValueError, TypeError, OverflowError):
            return None
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_convert(None)
    return out


def parse_dates(s: pd.Series, probe_only: bool = False) -> pd.Series | None:
    """문자열 날짜 열을 날짜로 읽는다. 90% 이상 읽히고, 4자리 연도가 보이며, 연도가 1800~2199일 때만.
    probe_only면 표본 200개만 확인하고 원래 열을 돌려준다 (프로필용 — 전체 파싱은 느릴 수 있음)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if _numeric(s) or column_kind(s) == "boolean":
        return None
    st = s.dropna().astype(str)
    if len(st) < 3:
        return None
    probe = st.sample(min(200, len(st)), random_state=SEED)
    if not probe.str.contains(DATE_LIKE, regex=True).mean() >= 0.9:
        return None
    pp = _to_dt(probe)
    if pp is None or pp.notna().mean() < 0.9 or not pp.dropna().dt.year.between(1800, 2199).all():
        return None
    if probe_only:
        return s
    return _to_dt(s.astype("string"))


FREQS = [("D", "일"), ("W", "주"), ("MS", "월"), ("QS", "분기"), ("YS", "연")]


def trend(df: pd.DataFrame, date: str, value: str | None) -> dict:
    if date not in df.columns:
        raise SpecError(f"열 '{date}'이 없습니다.")
    dt = parse_dates(df[date])
    if dt is None:
        raise SpecError(f"'{date}' 열을 날짜로 읽을 수 없습니다.")
    d = pd.DataFrame({"t": dt})
    if value:
        if value not in df.columns or not _numeric(df[value]):
            raise SpecError("값 열은 수치형이어야 합니다.")
        d["v"] = pd.to_numeric(df[value], errors="coerce")
    d = d.dropna(subset=["t"])
    if d.empty:
        raise SpecError("날짜 값이 없습니다.")
    span = (d["t"].max() - d["t"].min()).days
    uniq = np.sort(d["t"].unique())
    gap = float(np.median(np.diff(uniq)) / np.timedelta64(1, "D")) if len(uniq) > 2 else 0.0
    width = {"D": 1, "W": 7, "MS": 30.4, "QS": 91.3, "YS": 365.25}
    # 구간이 200개를 넘지 않고, 날짜 간격(예: 월별 데이터)보다 좁지 않은 가장 촘촘한 단위 — 빈 구간만 늘어나지 않게
    freq, label = next(((f, lb) for f, lb in FREQS if span / width[f] <= 200 and width[f] >= gap * 0.9), FREQS[-1])
    g = d.set_index("t").resample(freq)
    counts = g.size()
    out: dict = {"date": date, "value": value, "unit": label, "x": [t.strftime("%Y-%m-%d") for t in counts.index],
                 "count": counts.astype(int).tolist()}
    if value:
        out["mean"] = [_f(v) for v in g["v"].mean()]
    return out


# ---------------------------------------------------------------- 섞인 열들의 연관 행렬 (수치·범주 함께)
def assoc_matrix(df: pd.DataFrame, target: str | None, max_cols: int = 25) -> dict:
    cols = _usable_columns(df, set())
    if target and target in cols:  # 타겟을 앞에 두고, 열이 많으면 타겟 연관이 큰 순으로 자름
        cols.remove(target)
        cols = [target] + cols
    idx = _sample_index(len(df), 5000)
    d = df.iloc[idx]
    if len(cols) > max_cols:
        if target and target in cols:
            ranked = sorted(cols[1:], key=lambda c: -(strength(d[c], d[target])[0] or 0))
            cols = [target] + ranked[: max_cols - 1]
        else:
            cols = cols[:max_cols]
    k = len(cols)
    m = np.full((k, k), np.nan)
    methods = [[""] * k for _ in range(k)]
    signed = [[False] * k for _ in range(k)]
    for i in range(k):
        m[i, i] = 1.0
        for j in range(i + 1, k):
            a, b = d[cols[i]], d[cols[j]]
            an, bn = _numeric(a) and a.nunique() > 2, _numeric(b) and b.nunique() > 2
            if an and bn:  # 수치끼리는 부호 있는 피어슨 r
                pr = pd.DataFrame({"a": a, "b": b}).dropna()
                v = _f(pr["a"].corr(pr["b"])) if len(pr) > 2 else None
                meth, sg = "r", True
            else:
                v, meth = strength(a, b)
                sg = False
            m[i, j] = m[j, i] = np.nan if v is None else v
            methods[i][j] = methods[j][i] = meth
            signed[i][j] = signed[j][i] = sg
    # 비슷한 것끼리 순서: 1 − |연관| 거리로 계층 군집한 잎 순서
    order = list(range(k))
    if k >= 3:
        try:
            dist = 1 - np.nan_to_num(np.abs(m), nan=0.0)
            np.fill_diagonal(dist, 0)
            order = [int(i) for i in leaves_list(linkage(squareform(dist, checks=False), "average"))]
        except Exception:  # noqa: BLE001
            pass
    return {"columns": cols, "kinds": [column_kind(d[c]) for c in cols],
            "matrix": [[_f(v) for v in row] for row in m], "methods": methods, "signed": signed,
            "cluster_order": order, "truncated": len(_usable_columns(df, set())) > max_cols}


# ---------------------------------------------------------------- 결측 패턴
def missing_pattern(df: pd.DataFrame, top: int = 12) -> dict:
    miss_cols = [str(c) for c in df.columns if df[c].isna().any()]
    if not miss_cols:
        return {"columns": [], "missing": [], "patterns": [], "complete_rows": int(len(df)), "corr": None, "n_rows": int(len(df))}
    na = df[miss_cols].isna()
    # 결측 조합(어떤 열들이 함께 비는지)별 행 수: 많이 나온 순
    vc = na.value_counts()  # 행마다 (열1 결측?, 열2 결측?, …) 조합의 개수, 많은 순
    patterns = [{"columns": [c for c, v in zip(miss_cols, k) if v], "count": int(v)} for k, v in vc.head(top).items()]
    corr = None
    if len(miss_cols) >= 2:
        cm = na.astype(float).corr()
        corr = [[_f(v) for v in row] for row in cm.to_numpy()]
    return {"columns": miss_cols, "missing": [int(na[c].sum()) for c in miss_cols], "patterns": patterns,
            "complete_rows": int((~na.any(axis=1)).sum()), "corr": corr, "n_rows": int(len(df))}


# ---------------------------------------------------------------- 진입점 (같은 파일·같은 요청은 다시 계산하지 않음)
@lru_cache(maxsize=64)
def _cached(path: str, mtime: float, kind: str, a: str | None, b: str | None, c: str | None, ds_key: tuple) -> dict:
    ds = dict(ds_key)
    df = read_dataset(ds)
    if kind == "association":
        return association(df, a or "")
    if kind == "relation":
        return relation(df, a or "", b or "")
    if kind == "pair":
        return pair(df, a or "", b or "", c or None)
    if kind == "trend":
        return trend(df, a or "", b or None)
    if kind == "matrix":
        return assoc_matrix(df, a or None)
    if kind == "missing":
        return missing_pattern(df)
    if kind == "quality":  # 데이터 점검 (타겟이 있으면 불균형·누수도)
        from .quality import check
        rows = None
        # 누수 점검용 연관 강도: 타겟 범주가 아주 많거나 열이 아주 많으면 오래 걸려 건너뜀 (업로드가 느려지지 않게)
        if a and a in df.columns and df.shape[1] <= 120 and (df[a].nunique() <= 50 or pd.api.types.is_numeric_dtype(df[a])):  # 회귀 타겟도
            try:
                rows = explore(ds, "association", a)["rows"]
            except Exception:  # noqa: BLE001 - 누수 점검은 보조라 연관 계산이 안 돼도 나머지 점검은 보여 준다
                rows = None
        return check(df, a, rows, b)
    raise SpecError(f"알 수 없는 탐색 종류: {kind}")


def explore(ds: dict, kind: str, a: str | None = None, b: str | None = None, c: str | None = None) -> dict:
    p = Path(ds["path"])
    key = tuple(sorted((k, ds[k]) for k in ("path", "encoding", "sep")))
    return _cached(str(p), p.stat().st_mtime, kind, a, b, c, key)
