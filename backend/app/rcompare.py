"""Python 결과와 R 결과 비교표 + 헤르메스 판정."""

import math
import re

LABEL = {"precision_at_k": "정밀도@K", "recall_at_k": "재현율@K", "ndcg_at_k": "NDCG@K", "hit_rate": "적중률", "coverage": "커버리지",
         "ndcg_vs_popularity": "인기 기반 대비 NDCG", "n_users": "사용자 수", "n_items": "상품 수", "n_eval_users": "검증 사용자 수",
         "density": "채워진 칸 비율", "n_rules": "규칙 수", "n_test_ratings": "숨긴 평점 수",
         "backtest_wape": "백테스트 평균 WAPE", "n_series": "시계열 수", "zero_share": "판매 0인 칸 비율",
         "accuracy": "정확도", "f1_macro": "F1 (macro)", "roc_auc": "ROC AUC", "rmse": "RMSE", "mae": "MAE",
         "r2": "R²", "t": "t 통계량", "df": "자유도", "p_value": "p-value", "cohens_d": "Cohen's d",
         "F": "F 통계량", "df_num": "자유도 (분자)", "df_denom": "자유도 (분모)", "eta_squared": "eta²",
         "U": "U 통계량", "rank_biserial": "순위이연 상관", "n_clusters": "군집 수", "silhouette": "실루엣",
         "calinski_harabasz": "Calinski-Harabasz", "davies_bouldin": "Davies-Bouldin", "inertia": "군집 내 제곱합",
         "bic": "BIC", "noise_ratio": "잡음 비율", "ari": "정답 일치 (ARI)", "nmi": "정답 일치 (NMI)",
         "n_anomalies": "이상치 수", "anomaly_rate": "이상치 비율", "n_up": "높게 튄 시점", "n_down": "낮게 튄 시점", "trend_strength": "추세 세기", "seasonal_strength": "계절 세기", "average_precision": "평균 정밀도 (AP)",
         "precision": "정밀도", "recall": "재현율", "explained_variance": "설명 분산 비율", "pc1_variance": "PC1 설명 분산",
         "components_for_80": "누적 80% 주성분 수", "kmo": "KMO (적합성)", "bartlett_p": "Bartlett 구형성 p", "rmsr": "잔차 상관 RMSR",
         "fit_p_value": "요인 수 적합도 p", "kl_divergence": "KL 발산", "trustworthiness": "이웃 보존도",
         "ref_silhouette": "정답 분리도 (실루엣)", "n_components": "차원 수", "mean_abs_kurtosis": "평균 |첨도| (비정규성)",
         "relative_error": "재구성 오차 비율", "sparsity": "희소성", "accuracy_all": "정확도 (전체 피처)", "f1_macro_all": "F1 (전체 피처)",
         "r2_all": "R² (전체 피처)", "rmse_all": "RMSE (전체 피처)", "n_selected": "고른 피처 수", "n_features": "전체 피처 수",
         "mape": "MAPE (평균 백분율 오차)", "naive_rmse": "RMSE (단순 예측)", "skill": "단순 예측 대비 개선", "aic": "AIC",
         "interval_coverage": "95% 구간 적중률 (검증)",
         "ljung_box_p": "잔차 자기상관 p (Ljung-Box)", "n": "분석 행 수", "n_events": "사건 수", "median_survival": "중앙 생존시간",
         "logrank_chi2": "로그순위 카이제곱", "concordance": "일치도 (C-index)", "lr_chi2": "우도비 카이제곱", "lr_p_value": "우도비 검정 p"}


def _num(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _row(name: str, label: str, py, r) -> dict:
    py, r = _num(py), _num(r)
    diff = None if py is None or r is None else r - py
    return {"key": name, "label": label, "python": py, "r": r, "diff": diff}


def _close(a: float, b: float, rel: float) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def norm_term(term: str) -> str:
    """Python(statsmodels·get_dummies)과 R(lm·glm)의 계수 이름을 맞춘다. 예: sex_male ↔ sexmale, const ↔ (Intercept)"""
    t = term.strip().strip("`").lower()
    if t in ("const", "(intercept)", "intercept"):
        return "(intercept)"
    return re.sub(r"[\W_]+", "", t)


def read_labels(py_path, r_path, task: str) -> dict | None:
    """비지도학습: Python·R이 행마다 배정한 군집(또는 이상치 표시·점수)을 읽는다. 행 수가 다르면 비교하지 않는다."""
    try:
        py = py_path.read_text().split("\n")
        r = r_path.read_text().split("\n")
    except OSError:
        return None
    py, r = [x for x in py if x.strip()], [x for x in r if x.strip()]
    if not py or len(py) != len(r):
        return None
    if task == "reduction":  # 행마다 줄인 좌표 (공백으로 구분)
        try:
            pm, rm = [[float(v) for v in x.split()] for x in py], [[float(v) for v in x.split()] for x in r]
        except ValueError:
            return None
        return {"task": task, "py": pm, "r": rm} if len(pm[0]) == len(rm[0]) else None
    if task == "anomaly":
        f = lambda rows: ([int(x.split()[0]) for x in rows], [float(x.split()[1]) for x in rows])  # noqa: E731
        (pf, ps), (rf, rs) = f(py), f(r)
        return {"task": task, "py_flag": pf, "r_flag": rf, "py_score": ps, "r_score": rs}
    return {"task": task, "py": [int(x) for x in py], "r": [int(x) for x in r]}


def agreement(labels: dict | None) -> dict | None:
    """행별 결과가 두 언어에서 얼마나 같은지: 군집은 ARI(번호가 달라도 같은 묶음이면 1), 이상치는 표시 일치·점수 순위상관."""
    if not labels:
        return None
    if labels["task"] == "reduction":
        return _embedding_agreement(labels["py"], labels["r"])
    if labels["task"] == "anomaly":
        from scipy.stats import spearmanr

        pf, rf = labels["py_flag"], labels["r_flag"]
        both, either = sum(a and b for a, b in zip(pf, rf)), sum(a or b for a, b in zip(pf, rf))
        rho = spearmanr(labels["py_score"], labels["r_score"]).statistic
        ps, rs = labels["py_score"], labels["r_score"]
        top = max((abs(v) for v in ps), default=0.0) or 1.0
        gap = max((abs(a - b) for a, b in zip(ps, rs)), default=0.0) / top  # 점수 최대 차이 (가장 큰 점수 대비)
        return {"flag_jaccard": both / either if either else 1.0, "score_spearman": float(rho) if math.isfinite(rho) else None,
                "score_rel_diff": gap if math.isfinite(gap) else None, "n": len(pf)}
    from sklearn.metrics import adjusted_rand_score

    return {"ari": float(adjusted_rand_score(labels["py"], labels["r"])), "n": len(labels["py"])}


def _embedding_agreement(py: list, r: list) -> dict:
    """차원축소: 축마다 두 언어 점수의 상관(부호 무관, PCA·요인분석은 1이어야 정상)과,
    각 행의 가까운 이웃 10개가 두 결과에서 얼마나 겹치는지(t-SNE처럼 좌표가 회전·반전돼도 비교 가능)."""
    import numpy as np
    from scipy.spatial.distance import cdist

    a, b = np.asarray(py, dtype=float), np.asarray(r, dtype=float)
    corrs = []
    for j in range(a.shape[1]):
        if a[:, j].std() > 0 and b[:, j].std() > 0:
            corrs.append(abs(float(np.corrcoef(a[:, j], b[:, j])[0, 1])))
    n = len(a)
    m = min(n, 2000)
    idx = (np.arange(m) * (n - 1)) // max(m - 1, 1)
    k = min(10, m - 1)

    def neighbors(e):
        d = cdist(e[idx], e[idx])
        np.fill_diagonal(d, np.inf)
        return np.argsort(d, axis=1, kind="stable")[:, :k]

    na, nb = neighbors(a), neighbors(b)
    overlap = float(np.mean([len(set(x) & set(y)) / k for x, y in zip(na, nb)]))
    return {"component_corr": min(corrs) if corrs else None, "neighbor_overlap": overlap, "n": n}


def selection_agreement(py: dict | None, r: dict | None) -> dict | None:
    """특성 선택: 두 언어가 고른 피처가 얼마나 겹치는지(자카드)와 피처 점수 순위가 얼마나 비슷한지(스피어만)."""
    if not py or not r:
        return None
    ps, rs = set(py.get("selected") or []), set(r.get("selected") or [])
    jac = len(ps & rs) / len(ps | rs) if ps | rs else 1.0
    a = {f["name"]: float(f["score"]) for f in py.get("features") or []}
    b = {f["name"]: float(f["score"]) for f in r.get("features") or []}
    names = [n for n in a if n in b]
    rho = None
    if len(names) >= 3:
        import pandas as pd

        rho = pd.Series([a[n] for n in names]).rank().corr(pd.Series([b[n] for n in names]).rank())
        rho = None if rho != rho else round(float(rho), 6)  # 점수가 모두 같으면 NaN
    top = max([abs(v) for v in a.values()] + [1e-12])  # 아주 작은 점수의 마지막 자리 차이는 무시 (가장 큰 점수의 1% 기준)
    gap = max((abs(a[n] - b[n]) / max(abs(a[n]), abs(b[n]), 0.01 * top, 1e-6) for n in names), default=0.0)
    return {"selected_jaccard": round(jac, 6), "rank_corr": rho, "score_rel_diff": round(gap, 8),
            "only_python": sorted(ps - rs), "only_r": sorted(rs - ps)}


def forecast_agreement(py: dict | None, r: dict | None) -> dict | None:
    """시계열: 두 언어의 검증 구간·미래 예측값이 얼마나 같은지(최대 상대 차이)와 고른 차수가 같은지."""
    if not py or not r:
        return None
    gap = 0.0
    for k in ("test_pred", "future"):
        a, b = py.get(k) or [], r.get(k) or []
        if len(a) != len(b):
            return {"forecast_rel_diff": None, "same_order": False}
        scale = max([abs(v) for v in a] + [1e-12])
        gap = max([gap] + [abs(x - y) / max(abs(x), abs(y), 1e-3 * scale) for x, y in zip(a, b)])
    same = py.get("order") == r.get("order") and py.get("seasonal_order") == r.get("seasonal_order")
    return {"forecast_rel_diff": round(gap, 10), "same_order": same}


def compare(algo: dict, py: dict, r: dict, same_split: bool, labels: dict | None = None) -> dict:
    metrics = [_row(k, LABEL.get(k, k), py["metrics"].get(k), r.get("metrics", {}).get(k))
               for k in dict.fromkeys([*py["metrics"], *r.get("metrics", {})])]
    train = [_row(k, LABEL.get(k, k), (py.get("train_metrics") or {}).get(k), (r.get("train_metrics") or {}).get(k))
             for k in (py.get("train_metrics") or {})]

    coefs = []
    if py.get("coefficients") and r.get("coefficients"):
        r_by = {norm_term(c["term"]): c for c in r["coefficients"]}
        for c in py["coefficients"]:
            rc = r_by.pop(norm_term(c["term"]), None)
            row = _row(c["term"], c["term"], c.get("coef"), rc and rc.get("coef"))
            row.update(r_term=rc and rc["term"], python_p=_num(c.get("p_value")), r_p=_num(rc and rc.get("p_value")),
                       python_se=_num(c.get("std_err")), r_se=_num(rc and rc.get("std_err")))
            coefs.append(row)
        for rc in r_by.values():  # R에만 있는 항
            row = _row(rc["term"], rc["term"], None, rc.get("coef"))
            row.update(r_term=rc["term"], python_p=None, r_p=_num(rc.get("p_value")), python_se=None, r_se=_num(rc.get("std_err")))
            coefs.append(row)

    extra = []
    pt, rt = py.get("test") or {}, r.get("test") or {}
    if pt.get("ci") and rt.get("ci"):
        extra = [_row("ci_low", "신뢰구간 하한", pt["ci"][0], rt["ci"][0]), _row("ci_high", "신뢰구간 상한", pt["ci"][1], rt["ci"][1])]
    r_post = {x["pair"]: x for x in rt.get("posthoc") or []}
    for x in pt.get("posthoc") or []:  # Tukey 사후검정: 같은 쌍끼리
        if x["pair"] in r_post:
            extra.append(_row(f"tukey_{x['pair']}", f"Tukey p ({x['pair']})", x["p_adj"], r_post[x["pair"]]["p_adj"]))

    r_grp = {g["name"]: g for g in ((r.get("survival") or {}).get("groups") or [])}
    if algo["id"] == "kaplan_meier":  # 그룹별 중앙 생존시간과 신뢰구간
        for g in (py.get("survival") or {}).get("groups") or []:
            rg = r_grp.get(g["name"]) or {}
            for k, lab in (("median", "중앙 생존시간"), ("median_lo", "하한"), ("median_hi", "상한")):
                extra.append(_row(f"{k}_{g['name']}", f"{lab} ({g['name']})", g.get(k), rg.get(k)))

    cv = []
    if py.get("cv") and r.get("cv"):
        k = py["cv"]["folds"]
        cv = [_row(f"cv_{m}", f"{k}겹 CV 평균 · {LABEL.get(m, m)}", py["cv"]["mean"].get(m), r["cv"]["mean"].get(m))
              for m in py["cv"]["mean"]]

    n_py, n_r = py.get("n_test"), r.get("n_test")
    if n_py is not None and n_py != n_r:
        same_split = False

    return {
        "same_split": same_split,
        "metrics": metrics + extra,
        "cv": cv,
        "train_metrics": train,
        "coefficients": coefs,
        "n": {"python": [py.get("n_train"), n_py], "r": [r.get("n_train"), n_r]},
        "feature_importance": r.get("feature_importance") or [],
        "agreement": (agr := selection_agreement(py.get("selection"), r.get("selection")) if algo["template"] == "select"
                      else forecast_agreement(py.get("forecast"), r.get("forecast")) if algo["template"] in ("timeseries", "demand") else agreement(labels)),
        "verdict": _verdict(algo, metrics + extra + cv, coefs, same_split, agr),
    }


def _verdict(algo: dict, metrics: list[dict], coefs: list[dict], same_split: bool, agr: dict | None = None) -> dict:
    # 구간 적중률은 1/검증 시점 수 단위로 움직여, 구간 끝에 걸린 한 시점만으로도 크게 갈림 → 판정은 예측값(forecast_rel_diff)으로
    metrics = [m for m in metrics if m["key"] != "interval_coverage"]
    if algo["id"] == "prophet":
        # 변화점 수는 0.01 경계에서 하나씩 갈릴 수 있어 판정에서 뺌
        coefs = [c for c in coefs if c["key"] != "changepoints_used"]
    pairs = [(m["python"], m["r"]) for m in metrics + coefs if m["python"] is not None and m["r"] is not None]
    missing = [c["label"] for c in coefs if c["python"] is None or c["r"] is None]
    exact = bool(pairs) and all(_close(a, b, 1e-6) for a, b in pairs) and not missing
    near = bool(pairs) and all(_close(a, b, 0.02) for a, b in pairs)
    cc = (agr or {}).get("component_corr")
    if algo["template"] == "select" and agr:
        # 같은 성능이라도 고른 피처나 점수가 다르면 완전 일치가 아님
        exact = exact and agr["selected_jaccard"] == 1 and agr["score_rel_diff"] < 1e-4
        near = near and agr["selected_jaccard"] >= 0.6
    if algo["template"] in ("timeseries", "demand") and agr:
        fd = agr.get("forecast_rel_diff")
        exact = exact and fd is not None and fd < 1e-6
        near = (near or (fd is not None and fd < 1e-3)) and fd is not None and fd < 0.02 and agr["same_order"]
    if agr and "flag_jaccard" in agr:
        # 지표(이상치 수·AUC)가 같아도 점수가 다르면 완전 일치가 아님
        sd = agr.get("score_rel_diff")
        exact = exact and agr["flag_jaccard"] == 1 and sd is not None and sd < 1e-6
    if algo["id"] in ("pca", "factor_analysis", "ica", "nmf") and cc is not None and cc < 0.9999:
        exact = False  # 지표가 같아도 축 방향이 다르면(분산이 0에 가까운 축 등) 완전 일치로 보지 않는다
        near = near and cc >= 0.99
    if algo["id"] == "tsne" and not exact:
        # t-SNE 좌표·KL은 구현마다 달라지는 게 정상 → 지도의 품질(이웃 보존도)이 비슷하면 '거의 같음'으로 본다
        tw = next((m for m in metrics if m["key"] == "trustworthiness" and m["diff"] is not None), None)
        near = tw is not None and abs(tw["diff"]) < 0.02
    gaps = [abs(m["diff"]) for m in metrics if m["diff"] is not None
            and m["key"] in ("accuracy", "roc_auc", "r2", "f1_macro", "silhouette", "ari", "average_precision", "trustworthiness", "explained_variance")]
    stats = algo["part"] == "statistics"
    points = []
    if exact:
        level = "match"
        points.append("Python과 R의 결과가 **소수점 6자리까지 일치**합니다. 두 구현이 같은 모델을 적합했다는 교차 검증입니다.")
    elif near:
        level = "close"
        points.append("두 언어가 **같은 품질의 지도**를 만들었습니다 (이웃 보존도 차이 2% 이내). 좌표와 KL 발산은 구현마다 다르게 나오는 게 정상입니다."
                      if algo["id"] == "tsne" else "Python과 R의 결과가 **거의 같습니다** (차이 2% 이내).")
    else:
        level = "differ"
        points.append("Python과 R의 결과에 **눈에 띄는 차이**가 있습니다.")
    if not same_split:
        points.append("이 실험은 Python의 테스트 행 정보가 없어 R이 자체 난수로 데이터를 나눴습니다. "
                      "다시 실행한 실험에서 비교하면 같은 테스트 행으로 비교됩니다.")
    elif algo["input_mode"] == "group":
        points.append("가설검정은 전체 데이터를 그대로 쓰므로 두 결과가 같아야 정상입니다.")
    elif algo["template"] == "select":
        points.append("두 언어 모두 **같은 학습/테스트 행**으로 피처를 고르고, 같은 기준 선형 모델로 '전체 피처 vs 고른 피처'를 비교했습니다.")
        if agr:
            j = agr["selected_jaccard"]
            points.append(f"고른 피처의 겹침(자카드) **{j:.2f}**"
                          + (" — 두 언어가 **같은 피처**를 골랐습니다." if j == 1 else
                             f" — Python만: {', '.join(agr['only_python']) or '없음'} / R만: {', '.join(agr['only_r']) or '없음'}.")
                          + (f" 피처 점수의 순위 상관 **{agr['rank_corr']:.3f}**." if agr.get("rank_corr") is not None else ""))
    elif algo["template"] == "survival":
        points.append("생존분석은 데이터를 나누지 않고 **두 언어 모두 같은 전체 행**(빈 값이 있는 행 제외)으로 실행했습니다. "
                      "같은 데이터면 결과가 같아야 정상입니다.")
    elif algo["template"] in ("timeseries", "demand") and algo["template"] != "ts_anomaly":
        points.append("두 언어 모두 **같은 학습/검증 구간**(마지막 시점들을 검증으로)으로 맞추고, 전체 데이터로 다시 학습해 미래를 예측했습니다.")
        if agr and agr.get("forecast_rel_diff") is not None:
            fd = agr["forecast_rel_diff"]
            points.append(f"예측값의 최대 상대 차이 **{fd:.2e}**"
                          + (" — 두 언어의 예측이 사실상 같습니다." if fd < 1e-3 else " — 예측이 조금 다릅니다." if fd < 0.02 else " — 예측이 꽤 다릅니다.")
                          + ("" if agr["same_order"] else " 자동 탐색이 고른 차수가 서로 다릅니다 (AIC가 비슷한 후보가 여럿)."))
        if algo["id"] == "prophet":
            points.append("Prophet은 Python(cmdstanpy)과 R(rstan)의 최적화 경로가 조금 달라 예측이 0.1% 안팎 다를 수 있습니다. "
                          "예측 구간은 난수 표본으로 만들어 언어마다 조금 다르고, 변화점 수는 판정에서 뺐습니다.")
    elif algo["input_mode"] == "unsupervised" or algo["template"] == "ts_anomaly":
        points.append("시계열 이상 탐지는 검증 구간 없이 **두 언어 모두 같은 전체 시점**을 분해했습니다." if algo["template"] == "ts_anomaly"
                      else "비지도학습은 데이터를 나누지 않고 **두 언어 모두 같은 전체 행**으로 실행했습니다.")
        if agr and "neighbor_overlap" in agr:
            cc, ov = agr.get("component_corr"), agr["neighbor_overlap"]
            if algo["id"] != "tsne" and cc is not None:
                points.append(f"축마다 두 언어의 점수 상관 **{cc:.6f}** (부호 무관) — "
                              + ("두 언어가 **같은 축**을 찾았습니다." if cc > 0.9999 else
                                 "거의 같은 축입니다." if cc >= 0.99 else "축이 조금 다릅니다."))
            points.append(f"각 행의 가까운 이웃 10개가 두 결과에서 겹치는 비율 **{ov:.1%}**"
                          + (" — 좌표 자체는 달라도(회전·반전) 이웃 구조를 비교한 값입니다." if algo["id"] == "tsne" else "."))
        elif agr and "ari" in agr:
            a = agr["ari"]
            points.append(f"행마다 배정된 군집을 맞춰 보면 **ARI {a:.4f}** — "
                          + ("두 언어가 **완전히 같은 군집**으로 나눴습니다 (군집 번호만 다를 수 있음)." if a > 0.9999 else
                             "거의 같은 군집입니다 (경계의 일부 행만 다름)." if a >= 0.9 else
                             "큰 틀은 비슷하지만 배정이 꽤 다릅니다." if a >= 0.5 else "군집이 상당히 다릅니다."))
        elif agr:
            points.append(f"이상치 표시가 겹치는 정도(자카드) **{agr['flag_jaccard']:.3f}**"
                          + (f", 이상 점수 순위 상관 **{agr['score_spearman']:.3f}**" if agr.get("score_spearman") is not None else "")
                          + " (1 = 완전히 같음).")
    else:
        points.append("두 언어 모두 **같은 학습/테스트 행**으로 실행했습니다.")
    if not exact and same_split:
        if stats:
            points.append("통계 모델은 같은 데이터면 결과가 같아야 합니다. 범주형 변수의 기준 범주나 결측 처리 차이가 없는지 확인하세요."
                          if level == "differ" else "강건 표준오차 계산 방식 등 세부 구현 차이로 마지막 자리 수치가 다를 수 있습니다.")
        else:
            points.append({
                "decision_tree": "의사결정나무는 sklearn과 rpart의 분할 후보 탐색·동점 처리가 달라 트리 모양이 조금 달라질 수 있습니다.",
                "random_forest": "랜덤포레스트는 난수 생성기가 언어마다 달라 같은 시드라도 다른 숲이 만들어집니다. "
                                 "또한 Python은 범주형을 원-핫으로, R(ranger)은 범주 그대로 다룹니다.",
                "xgboost": "XGBoost는 같은 라이브러리지만 행·열 샘플링 난수와 범주형 처리 방식(원-핫 vs 범주형 지원)이 달라 차이가 생깁니다.",
                "lightgbm": "LightGBM은 같은 라이브러리지만 Python은 범주형을 모든 수준으로, R은 첫 수준을 뺀 원-핫으로 넣어 분할이 조금 달라질 수 있습니다.",
                "svm": "SVM은 같은 libsvm 엔진이지만 R(e1071)은 원-핫 변수까지 표준화하고, 확률은 내부 교차검증으로 보정해 AUC가 조금 다를 수 있습니다.",
                "linear_model": "규제 선형 모델은 R(glmnet)이 좌표 하강법으로, Python은 scikit-learn 해법으로 같은 목적식을 풀어 보통 소수 여러 자리까지 같습니다.",
                "extra_trees": "엑스트라 트리는 난수 생성기가 언어마다 달라(R은 ranger의 extratrees 분할) 같은 시드라도 다른 숲이 만들어집니다.",
                "gradient_boosting": "그래디언트 부스팅은 깊이의 뜻이 다릅니다: sklearn max_depth=3은 잎 최대 8개, R gbm interaction.depth=3은 분할 3번(잎 약 4개)입니다. 행 샘플링 난수도 다릅니다.",
                "adaboost": "에이다부스트는 R(adabag)에 학습률이 없고 가중치 계산식(Zhu)만 같게 맞췄습니다. 트리 분할 동점 처리 차이로 조금 달라질 수 있습니다.",
                "naive_bayes": "나이브 베이즈는 Python이 원-핫 열에도 정규분포를 가정하고, R(e1071)은 범주형을 빈도로 다뤄 범주형 피처가 많으면 차이가 커집니다.",
                "mlp": "MLP는 R(nnet)이 은닉층 1개·로지스틱 활성화·BFGS 최적화만 지원해 구조부터 다릅니다. 차이가 큰 게 정상이며, 데이터가 작으면 R 쪽이 과적합되기 쉽습니다.",
                "kmeans": "K-평균은 시작 중심을 고르는 방법(Python k-means++, R 무작위)과 갱신 방식(Lloyd vs Hartigan-Wong)이 달라, "
                          "데이터가 뚜렷이 나뉘지 않으면 다른 국소 해에 도달할 수 있습니다. 행별 일치도(ARI)로 실제 차이를 보세요.",
                "hierarchical": "계층적 군집은 난수가 없어 보통 같지만, 거리가 같은 쌍(동점)을 합치는 순서가 달라 경계 행이 바뀔 수 있습니다.",
                "dbscan": "DBSCAN은 두 구현이 같은 정의(최소 이웃 수에 자기 자신 포함)를 쓰므로 보통 같습니다. "
                          "경계 행이 두 군집 모두에 닿으면 어느 군집에 붙을지만 다를 수 있습니다.",
                "gmm": "가우시안 혼합은 초기값(Python: K-평균, R mclust: 계층적 군집)과 공분산 안정화 방식이 달라 확률·BIC가 조금 다를 수 있습니다.",
                "stl_anomaly": "STL 이상 탐지는 두 언어가 같은 국소 회귀 분해(원 논문의 Fortran 구현을 옮긴 것)에 같은 창·차수·반복 횟수를 넣어, 로버스트 분해를 끄면 늘 같습니다. "
                               "로버스트 분해는 시점 수가 홀수면 같고, 짝수면 반복 중 가중치 계산이 조금 달라져(중앙값을 고르는 부분) 몇 번째 반복부터 추세·계절이 조금 달라질 수 있습니다. "
                               "이상으로 표시한 시점이 같은지(자카드)로 보세요.",
                "stat_outlier": "통계적 이상치는 두 언어가 같은 정의(선형 보간 사분위 = R quantile type 7, 표본 표준편차, MAD × 1.4826)를 써서 점수까지 같아야 정상입니다.",
                "mahalanobis": "마할라노비스 거리는 일반 추정이면 평균·공분산이 같아 점수까지 같습니다. 로버스트(MCD)는 '가장 촘촘한 절반의 행'을 무작위 출발점에서 찾아가는 근사라, "
                               "촘촘함이 거의 같은 묶음이 여럿이면(정상 데이터가 고른 타원 모양일 때 흔함) 두 구현(Python FastMCD, R robustbase)이 몇 행 다른 묶음을 골라 점수가 조금 다릅니다. "
                               "이상치 표시는 대개 같고, 변수가 많을수록(대략 10개 이상) 차이가 커집니다. 일반 추정으로 바꾸면 늘 같습니다.",
                "isolation_forest": "아이솔레이션 포레스트는 무작위 분할이라 언어마다 다른 트리가 만들어집니다. "
                                    "같은 행을 이상으로 보는지(자카드)와 점수 순위 상관으로 비교하세요.",
                "pca": "PCA는 난수 없이 같은 고유분해를 하므로 보통 소수 여러 자리까지 같습니다. 고윳값이 거의 같은 주성분끼리는 방향이 섞일 수 있습니다.",
                "factor_analysis": "요인분석은 두 언어가 같은 최대우도 목적식을 같은 방법(L-BFGS-B)으로 풀지만, 수렴 판정의 미세한 차이로 마지막 자리가 다를 수 있습니다.",
                "tsne": "t-SNE는 근사 계산(Barnes-Hut)과 반복 최적화의 세부 구현이 달라, 같은 시작 배치라도 좌표가 다르게 나옵니다. "
                        "좌표 대신 이웃 보존도와 이웃 겹침 비율로 비교하세요.",
                "ica": "독립성분 분석은 두 언어가 같은 백색화·같은 시작값(단위행렬)·같은 고정점 반복을 써서 보통 같은 성분이 나옵니다. "
                       "고윳값이 거의 같은 주성분이 있으면 백색화 방향이 달라져 성분이 바뀔 수 있습니다.",
                "nmf": "NMF는 두 언어가 같은 시작값(NNDSVDa)과 같은 곱셈 갱신을 써서 보통 같지만, 10번마다 하는 수렴 판정이 경계에 걸리면 반복 횟수가 달라질 수 있습니다.",
                "mutual_info": "상호정보량은 scikit-learn이 같은 값(동점)을 깨려고 아주 작은 난수 잡음을 더합니다. R도 같은 크기의 잡음을 더하지만 난수가 달라, "
                               "값의 종류가 적은 수치형 피처(등급·횟수 등)는 점수가 조금 다를 수 있습니다. 고른 피처가 같은지로 보세요.",
                "rfe": "RFE는 두 언어가 같은 기준 모델(Ridge·로지스틱 = glmnet)을 반복 학습해 보통 같은 순서로 피처를 뺍니다.",
                "lasso_select": "Lasso 선택은 두 언어가 같은 목적식을 풀지만(scikit-learn vs glmnet), 계수가 0 경계에 아주 가까운 피처는 해법의 허용 오차에 따라 포함 여부가 갈릴 수 있습니다.",
                "permutation_select": "순열 중요도는 랜덤포레스트와 값 섞기의 난수가 언어마다 달라 점수가 다르게 나오는 게 정상입니다. "
                                      "상위 피처가 겹치는지(자카드)와 순위 상관으로 보세요.",
                "arima": "ARIMA는 두 언어가 같은 최대우도(칼만 필터)를 풀지만 최적화 방법과 차분 구간의 초기값 처리(statsmodels: 확산 초기화, R: 차분한 계열의 우도)가 달라, "
                         "계수·AIC가 소수 3~4자리에서 다를 수 있습니다. 예측값이 거의 같으면 같은 모형입니다.",
                "kaplan_meier": "카플란-마이어는 계산식이 정해져 있어 두 언어가 같아야 합니다. 차이가 나면 사건 여부 값이나 그룹 수준의 해석을 확인하세요.",
                "cox": "Cox 회귀는 두 언어가 같은 Efron 부분우도를 뉴턴법으로 풀어 보통 소수 여러 자리까지 같습니다. 수렴 기준이 달라 마지막 자리가 다를 수 있습니다.",
                "holt_winters": "홀트-윈터스는 두 언어가 같은 시작값(R HoltWinters 방식)과 같은 목적식(한 시점 앞 오차 제곱합)을 쓰지만, "
                                "같은 L-BFGS-B라도 수치 미분 간격 등 세부 설정이 달라(Python: scipy, R: optim) 평활 계수의 마지막 자리가 다를 수 있습니다.",
                "lof": "LOF는 같은 정의라 보통 같지만, 거리가 같은 이웃(동점)이 많으면 k번째 이웃이 달라져 점수가 조금 달라질 수 있습니다.",
                "popularity": "추천 모델은 두 언어가 같은 숨긴 기록·같은 계산식·같은 동점 처리(인기 순 → 상품 이름 순)를 써서 보통 소수 여러 자리까지 같습니다.",
                "item_cf": "추천 모델은 두 언어가 같은 숨긴 기록·같은 계산식·같은 동점 처리(인기 순 → 상품 이름 순)를 써서 보통 소수 여러 자리까지 같습니다.",
                "content_based": "추천 모델은 두 언어가 같은 숨긴 기록·같은 계산식·같은 동점 처리(인기 순 → 상품 이름 순)를 써서 보통 소수 여러 자리까지 같습니다. 단어 나누기는 scikit-learn 기본 규칙(두 글자 이상 단어, 소문자)을 R 정규식으로 따랐습니다. 다만 악센트가 따로 저장된 글자나 터키어 İ·그리스어 끝 시그마처럼 소문자 바꾸기 규칙이 다른 글자가 상품 이름에 있으면 단어가 조금 다르게 나뉠 수 있습니다.",
                "assoc_rules": "추천 모델은 두 언어가 같은 숨긴 기록·같은 계산식·같은 동점 처리(인기 순 → 상품 이름 순)를 써서 보통 소수 여러 자리까지 같습니다.",
                "als": "추천 모델은 두 언어가 같은 숨긴 기록·같은 계산식·같은 동점 처리(인기 순 → 상품 이름 순)를 써서 보통 소수 여러 자리까지 같습니다. 행렬 분해의 시작값을 난수 대신 정해진 수열로 두어 두 언어가 같은 해에 도달합니다.",
                "user_cf": "추천 모델은 두 언어가 같은 숨긴 기록·같은 계산식·같은 동점 처리(인기 순 → 상품 이름 순)를 써서 보통 소수 여러 자리까지 같습니다.",
                "ease": "추천 모델은 두 언어가 같은 숨긴 기록·같은 계산식·같은 동점 처리(인기 순 → 상품 이름 순)를 써서 보통 소수 여러 자리까지 같습니다. 닫힌 해(역행렬)라 반복 학습이 없습니다.",
                "rp3beta": "추천 모델은 두 언어가 같은 숨긴 기록·같은 계산식·같은 동점 처리(인기 순 → 상품 이름 순)를 써서 보통 소수 여러 자리까지 같습니다.",
                "bpr": "추천 모델은 두 언어가 같은 숨긴 기록·같은 계산식·같은 동점 처리(인기 순 → 상품 이름 순)를 써서 보통 소수 여러 자리까지 같습니다. 시작값·처리 순서·'안 산 상품' 고르기를 난수 대신 정해진 수열로 두고, 묶음마다 경사를 같은 순서로 더해 두 언어가 같은 해에 도달합니다.",
                "markov": "추천 모델은 두 언어가 같은 숨긴 기록·같은 계산식·같은 동점 처리(인기 순 → 상품 이름 순)를 써서 보통 소수 여러 자리까지 같습니다.",
                "hybrid": "추천 모델은 두 언어가 같은 숨긴 기록·같은 계산식·같은 동점 처리(인기 순 → 상품 이름 순)를 써서 보통 소수 여러 자리까지 같습니다. 이름 쪽 단어 나누기는 콘텐츠 기반과 같은 규칙입니다(특수한 소문자 규칙을 가진 글자에서만 조금 다를 수 있음).",
                "knn_baseline": "평점 예측은 두 언어가 같은 숨긴 평점으로 같은 계산을 해 보통 소수 여러 자리까지 같습니다. 이웃 동점은 평가 기록 순으로 고릅니다.",
                "svdpp": "SVD++는 시작값을 난수 대신 정해진 수열로 두고 사용자 순서대로 같은 경사 갱신을 반복해, 두 언어가 같은 해에 도달합니다.",
                "bias_baseline": "평점 예측은 두 언어가 같은 숨긴 평점으로 같은 계산을 번갈아 반복해 보통 소수 여러 자리까지 같습니다.",
                "svd_rating": "평점 행렬 분해는 시작값을 난수 대신 정해진 수열로 두고 같은 규제 최소제곱을 번갈아 풀어, 두 언어가 같은 해에 도달합니다.",
                "sarimax": "SARIMAX는 두 언어가 같은 영향 변수 행렬(Python이 만든 원-핫·미래 가정값)로 같은 '회귀 + 계절 ARIMA 오차' 모형을 최대우도로 풀지만, "
                           "차분(d·D)이 있으면 우도의 정의가 다르고(statsmodels: 차분 전 계열에 확산 초기화, R arima: 차분한 계열의 정확 우도), "
                           "AR·MA가 서로 거의 상쇄되는(예: sar1 ≈ 0.99, sma1 ≈ −0.97) 평평한 우도에서는 두 최적화가 다른 지점에 멈추기도 해 예측이 몇 % 다를 수 있습니다. "
                           "계수의 부호·크기가 비슷하면 같은 모형으로 보고, 크게 다르면 차수를 줄여 보세요. "
                           "상수항은 R의 '평균'을 statsmodels 기준(ARMA 식 안의 상수)으로 바꿔 비교합니다.",
                "lgbm_demand": "LightGBM 수요예측은 두 언어가 같은 LightGBM 4 엔진을 결정적 설정(deterministic·한 스레드)으로 돌리고, Python이 만든 영향 변수 행렬·달력과 같은 피처 순서를 써서 보통 소수 여러 자리까지 같습니다.",
                "croston": "Croston·SBA·TSB는 계산식이 정해진 지수평활이라, 두 언어가 같은 (시계열, 시점) 행렬과 같은 백테스트 구간을 쓰면 소수 여러 자리까지 같습니다.",
                "lgbm_global": "전역 LightGBM은 두 언어가 같은 LightGBM 4 엔진을 결정적 설정(deterministic·한 스레드)으로 돌리고, 같은 행렬·달력·피처 순서(이동평균도 같은 순서로 더함)를 써서 보통 소수 여러 자리까지 같습니다. LightGBM 버전이 다르면 나무가 달라질 수 있습니다.",
                "knn": "KNN은 R(kknn)이 원-핫 변수까지 표준화하고 거리가 같은 이웃을 다르게 처리해, 범주형 피처가 있으면 이웃이 조금 달라집니다.",
            }.get(algo["id"], "구현 라이브러리가 달라 약간의 차이가 생길 수 있습니다."))
            cv_gaps = [abs(m["diff"]) for m in metrics if m["diff"] is not None
                       and m["key"] in ("cv_accuracy", "cv_roc_auc", "cv_r2", "cv_f1_macro")]
            if gaps and max(gaps) < 0.02:
                points.append(f"주요 지표 차이가 {max(gaps):.4f}로 작아, 결과가 구현에 따라 흔들리지 않는 **안정적인 모델**로 볼 수 있습니다.")
            elif gaps and cv_gaps and max(cv_gaps) < max(gaps):
                points.append(f"한 번 나눈 테스트에서는 차이가 {max(gaps):.4f}지만, **교차검증 평균으로 보면 {max(cv_gaps):.4f}로 줄어듭니다**. "
                              "테스트 조각 하나의 차이는 일부 운이었고, 평균적인 성능은 두 구현이 비슷합니다.")
            elif gaps:
                points.append(f"주요 지표 차이가 {max(gaps):.4f}입니다. 차이가 크면 데이터가 작거나 모델이 난수에 민감하다는 신호이니, "
                              + ("시드를 바꿔 여러 번 실행해 확인해 보세요." if cv_gaps else "교차검증을 켜고 다시 실행해 평균으로 확인해 보세요."))
    if missing:
        points.append(f"한쪽에만 있는 계수: {', '.join(missing[:6])} — 범주형 수준 이름이나 기준 범주 처리를 확인하세요.")
    return {"level": level, "points": points}
