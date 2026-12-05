"""데이터 점검: 올린 데이터에 '비정상'이 있으면 알려 주고, 원하면 정리한 사본을 새 데이터셋으로 만든다.

점검 항목: 숨은 결측 표기('?', '-', 빈칸 등) · 숫자 열이 문자로 읽힘 · 무한대 · 센티널 값(-999 등) · 있을 수 없는 음수 ·
같은 범주의 다른 표기(대소문자·공백) · 값이 하나뿐인 열 · 중복 행 · 범주가 아주 많은 열 · 결측이 많은 열 ·
타겟 결측 · 클래스 불균형 · 타겟 누수 의심 · 열별 이상치(IQR) 요약.

결과(값 예시 포함)는 화면(로컬)에만 쓰고, 헤르메스(LLM)에는 llm_summary()의 열 이름·종류·개수만 보낸다.
원본 파일은 바꾸지 않는다: clean()은 정리한 사본 DataFrame을 돌려주고, 호출한 쪽이 새 데이터셋으로 저장한다.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .datasets import ID_NAME, column_kind

# pandas가 기본으로 결측으로 읽지 않는 흔한 '빈 값' 표기 (소문자·앞뒤 공백 제거 후 비교). 'unknown'은 실제 범주일 때가 많아 뺀다.
HIDDEN_NA = {"?", "??", "-", "--", "---", ".", "..", "...", "_", "없음", "미상", "모름", "해당없음", "해당 없음", "미입력", "결측",
             "n.a.", "n.a", "na.", "#value!", "#div/0!", "#ref!", "#n/a", "#null!", "#num!", "missing", "nil", "(blank)", "blank"}
SENTINELS = (-1, -9, -99, -999, -9999, -99999, 99, 999, 9999, 99999, 999999, 9999999)
# 열 이름으로 '0 이상이어야 하는' 값을 짐작 (환불·순변동처럼 부호가 있을 수 있는 금액·매출·개수류는 뺌)
NONNEG_TOKENS = {"age", "height", "weight", "price", "income", "salary", "length", "width", "area", "duration", "distance",
                 "visits", "visitors", "bmi"}
NONNEG_KO = ("나이", "연령", "신장", "체중", "몸무게", "가격", "소득", "급여", "면적", "거리", "방문")
LEVEL_ORDER = {"bad": 0, "warn": 1, "info": 2}


def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _date_like(s: pd.Series) -> bool:
    """문자 열이 대부분 날짜로 읽히면 True (ID·범주가 아니라 시간 열)."""
    if not _is_text(s):
        return False
    t = s.dropna().astype(str).head(200)
    if not len(t) or t.str.fullmatch(r"\s*-?\d+(\.\d+)?\s*").mean() > 0.5:  # 숫자 문자열은 날짜로 보지 않음
        return False
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bool(pd.to_datetime(t, errors="coerce").notna().mean() > 0.9)


def _hidden_mask(s: pd.Series) -> pd.Series:
    """문자 열에서 숨은 결측 표기(공백뿐인 칸 포함)인 칸."""
    if not _is_text(s):
        return pd.Series(False, index=s.index)
    t = s.dropna().astype(str).str.strip()
    hit = (t == "") | t.str.lower().isin(HIDDEN_NA)
    return hit.reindex(s.index, fill_value=False)


def _to_number(s: pd.Series) -> pd.Series:
    """'1,234' · ' 12 ' 같은 문자 숫자를 수치로 (안 되면 NaN)."""
    t = s.astype(str).str.strip().str.replace(r"(?<=\d),(?=\d{3}(\D|$))", "", regex=True)
    return pd.to_numeric(t, errors="coerce")


def _numeric_text(s: pd.Series) -> tuple[pd.Series, int] | None:
    """숫자 열인데 문자로 읽힌 열이면 (수치로 바꾼 열, 숫자로 못 읽은 칸 수). 숨은 결측 표기는 결측으로 친다."""
    if not _is_text(s):
        return None
    t = s.mask(_hidden_mask(s)).dropna()
    if len(t) < 5:
        return None
    num = _to_number(t)
    ok = num.notna().mean()
    if ok < 0.9 or num.notna().sum() < 5:
        return None
    full = pd.Series(np.nan, index=s.index)
    full[num.index] = num
    return full, int(num.isna().sum())


def _sentinels(x: pd.Series) -> list[tuple[float, int]]:
    """나머지 값들과 동떨어진 곳에 반복해 나오는 특수 코드(-999, 9999 등): [(값, 개수)]."""
    x = pd.to_numeric(x, errors="coerce").dropna()
    x = x[np.isfinite(x)]
    out = []
    for v in SENTINELS:
        k = int((x == v).sum())
        if k < 2:
            continue
        rest = x[x != v]
        if len(rest) < 10:
            continue
        q1, q3 = np.percentile(rest, [25, 75])
        iqr = q3 - q1
        if iqr <= 0:
            continue
        if (v < rest.min() and v < q1 - 3 * iqr) or (v > rest.max() and v > q3 + 3 * iqr):
            out.append((float(v), k))
    return out


def _nonneg_name(name: str) -> bool:
    low = str(name).lower()
    return any(t in NONNEG_TOKENS for t in re.split(r"[^a-z0-9]+", low)) or any(k in str(name) for k in NONNEG_KO)


def _label_groups(s: pd.Series) -> list[list[str]]:
    """대소문자·앞뒤 공백만 다른 범주 표기 묶음 (많이 쓴 표기가 앞)."""
    if not _is_text(s):
        return []
    t = s.dropna().astype(str)
    t = t[~_hidden_mask(t)]
    if t.nunique() > 300:
        return []
    vc = t.value_counts()
    key = vc.index.to_series().str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    groups = []
    for _, idx in key.groupby(key).groups.items():
        if len(idx) > 1:
            groups.append(sorted(idx, key=lambda v: -vc[v]))
    return sorted(groups, key=lambda g: -sum(vc[v] for v in g))


def _outlier_row(name: str, x: pd.Series) -> dict | None:
    x = pd.to_numeric(x, errors="coerce").dropna()
    x = x[np.isfinite(x)]
    if len(x) < 20 or x.nunique() <= 10:
        return None
    log = bool(x.min() > 0 and x.skew() > 1)  # 오른쪽 꼬리가 긴 양수(소득·금액 등)는 로그 눈금에서 판단 — 꼬리 전체가 이상치로 잡히지 않게
    z = np.log10(x) if log else x
    q1, q3 = np.percentile(z, [25, 75])
    iqr = q3 - q1
    if iqr <= 0:
        return None
    mild = int(((z < q1 - 1.5 * iqr) | (z > q3 + 1.5 * iqr)).sum())
    extreme = int(((z < q1 - 3 * iqr) | (z > q3 + 3 * iqr)).sum())
    back = (lambda v: float(10 ** v)) if log else float
    return {"column": name, "n": int(len(x)), "mild": mild, "extreme": extreme, "log": log,
            "lo": back(q1 - 1.5 * iqr), "hi": back(q3 + 1.5 * iqr)}


def _target_info(y: pd.Series, task: str | None = None) -> dict | None:
    """분류 타겟이면 클래스 분포 요약 (회귀로 분석 중이면 없음)."""
    y = y.dropna()
    if not len(y) or task in ("regression", "forecast", "survival"):
        return None
    numeric = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    if numeric and (y.nunique() > 10 or (task is None and y.nunique() > 2 and (y % 1 == 0).all() and y.nunique() > 5)):
        return None
    vc = y.astype(str).value_counts()
    if len(vc) < 2 or len(vc) > 50:
        return None
    return {"n_classes": int(len(vc)), "minority": str(vc.index[-1]), "minority_share": float(vc.iloc[-1] / vc.sum()),
            "majority_share": float(vc.iloc[0] / vc.sum()), "rare": [str(k) for k, v in vc.items() if v < 5],
            "counts": [{"value": str(k), "count": int(v)} for k, v in vc.head(20).items()]}


def _issue(id_: str, level: str, title: str, detail: str, columns: list[str], count: int, fix: str | None = None, optional: bool = False) -> dict:
    """optional=True: 고칠 수는 있지만 진짜 값을 잃을 수 있어 기본으로 체크하지 않는 정리."""
    return {"id": id_, "level": level, "title": title, "detail": detail, "columns": columns, "count": int(count), "fix": fix, "optional": optional}


def _quote(vals, k: int = 3) -> str:
    return ", ".join(f"'{v}'" for v in list(vals)[:k])


def check(df: pd.DataFrame, target: str | None = None, association_rows: list[dict] | None = None, task: str | None = None) -> dict:
    """데이터 점검. association_rows: 타겟과 각 열의 연관 강도(explore.association) — 누수 의심에 씀. task: 지금 분석 유형(회귀면 불균형 점검 안 함)."""
    n = len(df)
    issues: list[dict] = []
    if target and target not in df.columns:
        target = None
    dates = {str(c) for c in df.columns if _date_like(df[c])}
    id_like = {str(c) for c in df.columns if str(c) not in dates and (ID_NAME.search(str(c))
               or (_is_text(df[c]) and df[c].nunique() == n and n > 20))}

    hidden = {str(c): int(_hidden_mask(df[c]).sum()) for c in df.columns}
    hidden = {c: k for c, k in hidden.items() if k}
    numtext = {}
    for c in df.columns:
        if (r := _numeric_text(df[c])) is not None:
            numtext[str(c)] = r
    for c, k in hidden.items():
        tokens = df[c][_hidden_mask(df[c])].astype(str).str.strip().replace("", "(빈칸)").value_counts().index
        issues.append(_issue("hidden_na", "warn", f"`{c}`: 빈 값을 뜻하는 표기 {k:,}칸",
                             f"{_quote(tokens)} 같은 값은 결측으로 읽히지 않아 하나의 범주(또는 문자)로 분석됩니다"
                             + (" — 이 때문에 숫자 열이 문자로 읽혔습니다." if c in numtext else "."), [c], k, "hidden_na"))
    for c, (num, bad) in numtext.items():
        s = df[c]
        left = s[num.isna() & s.notna() & ~_hidden_mask(s)].astype(str).value_counts().index
        risky = bad >= 5 or bad > 0.01 * len(num.dropna())  # '10+'·'3단계' 같은 진짜 값일 수 있음 → 숫자로 바꾸면 사라지므로 기본 해제
        issues.append(_issue("numeric_text", "warn" if risky else "bad", f"`{c}`: 숫자 열인데 문자로 읽힘",
                             "숫자가 아닌 값이 섞여 있어 열 전체가 범주형으로 처리됩니다 (평균·상관·히스토그램이 안 나오고, 모델은 값마다 다른 범주로 봅니다)."
                             + (f" 숫자로 못 읽는 값 {bad:,}칸: {_quote(left)}." + (" 이 값들이 뜻이 있는 값이라면 숫자로 바꿀 때 사라지니 먼저 확인하세요." if risky else "")
                                if bad else " 쉼표·공백·빈 값 표기만 정리하면 모두 숫자입니다."),
                             [c], int(len(num.dropna())), "numeric_text", optional=risky))

    outliers = []
    for c in df.columns:
        name = str(c)
        s = numtext[name][0] if name in numtext else df[c]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or name in id_like:
            continue
        x = pd.to_numeric(s, errors="coerce")
        k_inf = int(np.isinf(x).sum())
        if k_inf:
            issues.append(_issue("inf", "bad", f"`{name}`: 무한대 값 {k_inf:,}칸", "0으로 나눈 결과 등이 들어 있습니다. 통계·그래프에서는 빠지고 일부 모델은 실패합니다.",
                                 [name], k_inf, "inf"))
        sent = _sentinels(x)
        for v, k in sent:
            issues.append(_issue("sentinel", "bad", f"`{name}`: 특수 코드로 보이는 값 {fmt_num(v)} ({k:,}칸)",
                                 f"다른 값들과 동떨어진 곳에 같은 값 {fmt_num(v)}이(가) 반복됩니다. '모름·미측정'을 숫자로 적는 코드라면 결측으로 바꿔야 평균·모델이 왜곡되지 않습니다."
                                 + (" 타겟 열이라 자동 정리에서는 건드리지 않습니다 — 원본에서 고치거나 그 행을 빼세요." if name == target else ""),
                                 [name], k, None if name == target else "sentinel"))
        if _nonneg_name(name):
            neg = x[(x < 0) & ~x.isin([v for v, _ in sent])]
            if len(neg):
                issues.append(_issue("negative", "warn", f"`{name}`: 있을 수 없는 음수 {len(neg):,}칸",
                                     f"열 이름으로 보면 0 이상이어야 하는데 음수(최소 {fmt_num(neg.min())})가 있습니다. 입력 오류인지 확인하세요.", [name], len(neg)))
        row = _outlier_row(name, x[~x.isin([v for v, _ in sent])])
        if row:
            outliers.append(row)
    ext = [o for o in outliers if o["extreme"] and o["extreme"] / o["n"] < 0.05]
    if ext:
        ext.sort(key=lambda o: -o["extreme"])
        issues.append(_issue("outliers", "warn" if any(o["extreme"] >= max(3, 0.01 * o["n"]) for o in ext) else "info",  # 극단값이 1% 이상인 열이 있을 때만 주의
                             f"극단적인 값(상자 3배 밖)이 있는 열 {len(ext)}개",
                             "; ".join(f"`{o['column']}` {o['extreme']:,}칸" for o in ext[:5])
                             + ". 측정·입력 오류인지 실제 극단값인지 분포 그래프에서 확인하세요. 오류라면 고치거나 지우고, 실제 값이라면 로그 변환이나 트리 모델이 덜 흔들립니다.",
                             [o["column"] for o in ext], sum(o["extreme"] for o in ext)))

    for c in df.columns:
        name = str(c)
        groups = _label_groups(df[c])
        if groups:
            k = int(df[c].astype(str).isin([v for g in groups for v in g[1:]]).sum())
            issues.append(_issue("labels", "warn", f"`{name}`: 같은 범주의 다른 표기 {len(groups)}묶음",
                                 "대소문자·앞뒤 공백만 다른 값이 서로 다른 범주로 세어집니다: "
                                 + "; ".join(" / ".join(f"'{v}'" for v in g[:3]) for g in groups[:3])
                                 + ". 약어(M/F 등)처럼 글자가 다른 표기는 자동으로 못 찾으니 범주 막대도 확인하세요.", [name], k, "labels"))

    for c in df.columns:
        name = str(c)
        s = df[c]
        nu = s.nunique(dropna=True)
        miss = int(s.isna().sum())
        if nu <= 1:
            issues.append(_issue("constant", "warn", f"`{name}`: " + ("값이 모두 비어 있음" if nu == 0 else "값이 하나뿐"),
                                 "모든 행이 같아 분석에 정보가 없습니다. 빼도 됩니다.", [name], n, "constant"))
            continue
        top = s.value_counts(normalize=True, dropna=False).iloc[0]
        if n >= 100 and top >= 0.99 and name != target and miss / max(n, 1) <= 0.5:
            issues.append(_issue("near_constant", "info", f"`{name}`: 거의 한 값 ({top:.1%})",
                                 "드문 값이 몇 행뿐이라 모델이 배울 정보가 거의 없습니다.", [name], int(round(n * (1 - top)))))
        if miss / max(n, 1) > 0.5 and name != target:
            issues.append(_issue("missing_heavy", "warn", f"`{name}`: 절반 넘게 비어 있음 ({miss / n:.0%})",
                                 "채워 넣은 값이 대부분이 되어 오히려 왜곡될 수 있습니다. 열을 빼거나 '비어 있음' 표시 열로 바꿔 보세요.", [name], miss))
        if _is_text(s) and name not in id_like and name not in dates and nu > 50 and name not in hidden and name not in numtext:
            issues.append(_issue("high_card", "info", f"`{name}`: 범주가 {nu:,}개",
                                 "원-핫 인코딩하면 열이 크게 늘고 드문 범주는 배울 수 없습니다. 상위 범주만 남기거나 묶는 것을 고려하세요.", [name], nu))

    dup = int(df.duplicated().sum())
    if dup:
        issues.append(_issue("duplicates", "warn" if id_like or dates else "info", f"완전히 같은 행 {dup:,}개",
                             ("ID·날짜까지 같은 행이라 같은 기록이 두 번 들어간 것으로 보입니다. " if id_like or dates else
                              "ID 열이 없어 실제로 값이 같은 서로 다른 행(같은 조건의 다른 사람·측정)일 수도 있습니다. ")
                             + "같은 기록이 두 번 들어갔다면 학습·테스트 양쪽에 같은 행이 들어가 성능이 부풀려집니다.", [], dup, "duplicates",
                             optional=not (id_like or dates)))
    rest = [c for c in df.columns if str(c) not in id_like]
    if id_like and len(rest) >= 2 and len(rest) < len(df.columns):
        dup2 = int(df.duplicated(subset=rest).sum()) - dup
        if dup2 > 0:
            issues.append(_issue("duplicates_id", "info", f"ID만 다르고 내용이 같은 행 {dup2:,}개",
                                 f"ID 열({', '.join(sorted(id_like))})만 다릅니다. 같은 대상이 두 번 등록된 것인지 확인하세요.", [], dup2))

    tinfo = None
    if target:
        y = df[target]
        tm = int(y.isna().sum() + _hidden_mask(y).sum())
        if tm:
            issues.append(_issue("target_missing", "warn", f"타겟 `{target}`이(가) 빈 행 {tm:,}개",
                                 "정답이 없는 행은 학습·평가에서 빠집니다.", [target], tm))
        yt = y.mask(_hidden_mask(y))
        tinfo = _target_info(yt, task)
        if tinfo:
            ms, k = tinfo["minority_share"], tinfo["n_classes"]
            ratio = ms * k  # 고른 분포(모든 클래스가 1/k)면 1 — 클래스가 많아도 고르면 불균형이 아님 (2클래스: 10% 미만 심각, 25% 미만 주의)
            if ratio < 0.5:
                issues.append(_issue("imbalance", "bad" if ratio < 0.2 else "warn", f"클래스 불균형: 가장 작은 클래스가 {ms:.1%}" + (f" ({k}개 클래스)" if k > 2 else ""),
                                     "모두 다수 클래스로 찍어도 정확도가 높게 나옵니다. 정확도 대신 F1·재현율·AUC(PR 곡선)를 보고, "
                                     "모델의 클래스 가중치(class_weight=balanced)나 임계값 조정을 고려하세요.", [target], int(round(ms * len(yt.dropna())))))
            if tinfo["rare"]:
                issues.append(_issue("rare_class", "warn", f"행이 5개 미만인 클래스 {len(tinfo['rare'])}개",
                                     "학습/테스트 층화 분할과 교차검증에서 이 클래스가 한쪽에 아예 없을 수 있습니다. 다른 클래스와 묶는 것을 고려하세요.", [target], len(tinfo["rare"])))
        for r in association_rows or []:
            if r.get("value") is not None and r["value"] >= 0.97 and r["feature"] != target:
                issues.append(_issue("leakage", "bad", f"`{r['feature']}`: 타겟과 거의 똑같이 움직임 (누수 의심)",
                                     f"타겟 `{target}`과의 연관 강도가 {r['value']:.3f}입니다. 정답을 알고 나서야 생기는 값(결과·사후 기록)이라면 "
                                     "예측 시점에 쓸 수 없으니 피처에서 빼야 합니다. 테스트 성능이 비현실적으로 높게 나오는 흔한 원인입니다.", [r["feature"]], 1))

    issues.sort(key=lambda i: LEVEL_ORDER[i["level"]])
    return {"n_rows": n, "issues": issues, "outliers": sorted(outliers, key=lambda o: -o["mild"]), "target": target, "target_info": tinfo, "task": task}


def fmt_num(v: float) -> str:
    return f"{int(v):,}" if float(v).is_integer() else f"{v:,.4g}"


def llm_summary(q: dict) -> list[dict]:
    """헤르메스(LLM)에 보낼 요약: 종류·심각도·열 이름·개수만 (값 예시·제목 문장은 보내지 않음, 5 미만 개수는 0).
    제목·설명(title·detail)에는 실제 값(-999, '?', 범주 표기)이 들어 있으므로 LLM 컨텍스트에 넣지 않는다."""
    return [{"id": i["id"], "level": i["level"], "columns": i["columns"][:5], "count": i["count"] if i["count"] >= 5 else 0}
            for i in q["issues"]]


# ---------------------------------------------------------------- 정리한 사본 만들기
FIXES = ("hidden_na", "inf", "numeric_text", "sentinel", "labels", "constant", "duplicates")
MISSING = ("keep", "drop", "impute", "impute_flag")


def clean(df: pd.DataFrame, fixes: list[str], missing: str = "keep", target: str | None = None,
          drop_target_na: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """고른 정리를 차례로 적용한 사본과 무엇을 했는지 설명 줄. target은 정리에서 건드리지 않는다
    (drop_target_na=False: 비지도학습의 정답 비교 열 — 비어 있어도 행을 지우지 않음)."""
    bad = [f for f in fixes if f not in FIXES]
    if bad or missing not in MISSING:
        raise ValueError(f"알 수 없는 정리 항목: {', '.join(bad) or missing}")
    d = df.copy()
    log: list[str] = []
    if target and target not in d.columns:
        target = None
    if "hidden_na" in fixes:
        k = 0
        for c in d.columns:
            m = _hidden_mask(d[c])
            if m.any():
                d.loc[m, c] = np.nan
                k += int(m.sum())
        if k:
            log.append(f"빈 값 표기 {k:,}칸을 결측으로 바꿈")
    if "numeric_text" in fixes:
        for c in list(d.columns):
            r = _numeric_text(d[c])
            if r is not None:
                num, badk = r
                d[c] = num
                log.append(f"`{c}`을(를) 숫자 열로 바꿈" + (f" (숫자로 못 읽은 {badk:,}칸은 결측)" if badk else ""))
    if "inf" in fixes:
        for c in d.columns:
            if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]):
                m = np.isinf(d[c].astype(float))
                if m.any():
                    d.loc[m, c] = np.nan
                    log.append(f"`{c}`의 무한대 {int(m.sum()):,}칸을 결측으로 바꿈")
    if "sentinel" in fixes:
        for c in d.columns:
            if c == target or not pd.api.types.is_numeric_dtype(d[c]) or pd.api.types.is_bool_dtype(d[c]):
                continue
            for v, k in _sentinels(d[c]):
                d[c] = d[c].mask(d[c] == v)
                log.append(f"`{c}`의 특수 코드 {fmt_num(v)} ({k:,}칸)을 결측으로 바꿈")
    if "labels" in fixes:
        for c in d.columns:
            groups = _label_groups(d[c])
            if groups:
                mapping = {v: g[0].strip() for g in groups for v in g if v != g[0].strip()}  # 많이 쓴 표기로, 앞뒤 공백은 떼고
                d[c] = d[c].map(lambda v, m=mapping: m.get(v, v) if isinstance(v, str) else v)
                log.append(f"`{c}`의 다른 표기 {len(mapping)}개를 많이 쓴 표기로 통일")
    if "constant" in fixes:
        const = [c for c in d.columns if c != target and d[c].nunique(dropna=True) <= 1]
        if const:
            d = d.drop(columns=const)
            log.append(f"값이 하나뿐인 열 {len(const)}개를 뺌: {', '.join(map(str, const))}")
    if "duplicates" in fixes:
        k = int(d.duplicated().sum())
        if k:
            d = d.drop_duplicates().reset_index(drop=True)
            log.append(f"완전히 같은 행 {k:,}개를 지움 (첫 행만 남김)")
    if missing != "keep":
        feats = [c for c in d.columns if c != target]
        if target and drop_target_na and d[target].isna().any():
            k = int(d[target].isna().sum())
            d = d[d[target].notna()].reset_index(drop=True)
            log.append(f"타겟이 빈 행 {k:,}개를 지움")
        if missing == "drop":
            before = len(d)
            d = d.dropna(subset=feats).reset_index(drop=True)
            log.append(f"빈 칸이 있는 행 {before - len(d):,}개를 지움 (남은 행 {len(d):,}개)")
        else:
            empty = [c for c in feats if d[c].isna().all()]
            if empty:  # 전부 빈 열은 채울 값이 없으니 뺌
                d = d.drop(columns=empty)
                log.append(f"값이 전부 빈 열 {len(empty)}개를 뺌: {', '.join(map(str, empty))}")
            miss_cols = [c for c in feats if c in d.columns and d[c].isna().any()]
            for c in miss_cols:
                m = d[c].isna()
                if missing == "impute_flag":
                    flag, i = f"{c}_결측", 2
                    while flag in d.columns:  # 같은 이름 열이 이미 있으면 번호를 붙임
                        flag, i = f"{c}_결측{i}", i + 1
                    d[flag] = m.astype(int)
                kind = column_kind(d[c])
                fill = d[c].median() if kind == "numeric" else d[c].mode(dropna=True).iloc[0]
                d[c] = d[c].fillna(fill)
            if miss_cols:
                log.append(f"빈 칸이 있는 열 {len(miss_cols)}개를 채움 (수치형은 중앙값, 범주형은 최빈값)"
                           + (" + 열마다 '_결측' 표시 열(0/1)을 추가" if missing == "impute_flag" else ""))
    return d, log
