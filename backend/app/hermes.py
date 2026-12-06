"""헤르메스 해설 (규칙 기반).

모든 수치는 실행 엔진이 계산한 결과 JSON에서만 가져온다 (기획서 9.4).
LLM 해설·대화는 Phase 2에서 이 모듈 뒤에 붙인다.
"""

import math

from .codegen import TASK_LABEL

VERSION = 2  # 해설 형식 버전: 바뀌면 예전 실험을 열 때 저장된 결과로 해설을 다시 만든다


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _quality_points(q: dict | None, with_target: bool) -> list[str]:
    """데이터 점검 결과 중 심각·주의 항목을 짧게 (제목에는 열 이름과 개수만 들어 있음)."""
    if not q:
        return []
    tgt_ids = {"imbalance", "rare_class", "leakage", "target_missing", "missing_target"}
    items = [i for i in q["issues"] if i["level"] in ("bad", "warn") and (with_target or i["id"] not in tgt_ids)]
    if not items:
        return ["데이터 점검: 눈에 띄는 비정상(숨은 결측 표기·특수 코드·중복 행·표기 흔들림 등)이 없습니다."]
    bad = sum(i["level"] == "bad" for i in items)
    head = f"데이터 점검에서 {len(items)}건을 찾았습니다" + (f" (심각 {bad}건)" if bad else "") + ": "
    shown = "; ".join(i["title"] for i in items[:4]) + (f" 외 {len(items) - 4}건" if len(items) > 4 else "")
    return [head + shown + ". 데이터 탐색 탭 맨 위 '데이터 점검' 카드에서 자세히 보고, 정리한 사본을 만들 수 있습니다."]


def dataset_insights(prof: dict, target: str | None = None, task: str | None = None, quality: dict | None = None) -> dict:
    n, cols = prof["n_rows"], prof["columns"]
    points = [f"{n:,}행 × {prof['n_cols']}열 데이터입니다."]
    missing = sorted((c for c in cols if c["missing"]), key=lambda c: -c["missing"])
    if missing:
        desc = ", ".join(f"`{c['name']}` {_pct(c['missing'] / n)}" for c in missing[:5])
        points.append(f"결측치가 있는 열이 {len(missing)}개 있습니다: {desc}. 머신러닝 모델은 자동으로 대체하고, 통계 모델은 해당 행을 제외합니다.")
    elif any(i["id"] in ("hidden_na", "sentinel") for i in (quality or {}).get("issues", [])):
        points.append("빈 칸으로 읽힌 결측은 없지만, 빈 값을 뜻하는 표기나 특수 코드가 있습니다 (아래 데이터 점검 참고).")
    else:
        points.append("결측치가 없습니다.")
    ids = [c["name"] for c in cols if c["id_like"]]
    if ids:
        points.append(f"ID처럼 보이는 열은 피처에서 기본 제외했습니다: {', '.join(f'`{i}`' for i in ids)}")
    if task in ("clustering", "anomaly", "reduction"):
        what = {"clustering": "군집 찾기(비슷한 행끼리 묶기)", "anomaly": "이상치 탐지",
                "reduction": "차원축소(여러 변수를 몇 개의 축으로 요약)"}[task]
        points.append(f"예제 설정: 타겟 없이 {what}를 합니다 (비지도학습 — 학습/테스트 분할 없이 전체 행 사용)."
                      + (f" `{target}` 열은 계산에 쓰지 않고, 결과를 실제 값과 맞춰 보는 정답 비교에만 씁니다." if target else ""))
        points += _quality_points(quality, False)
        return {"points": points, "recommended_algorithm": {"clustering": "kmeans", "anomaly": "isolation_forest", "reduction": "pca"}[task],
                "suggested_target": target or prof["suggested_target"], "task": task}
    tgt = next(c for c in cols if c["name"] == (target or prof["suggested_target"]))
    task = task or tgt["task"]
    if target:
        points.append(f"예제 설정에 따라 `{tgt['name']}`을(를) 분석합니다 → {TASK_LABEL[task]}.")
    else:
        points.append(f"타겟 후보로 `{tgt['name']}`을(를) 골랐습니다 → {TASK_LABEL[task]} 문제로 보입니다.")
    with_target = (quality or {}).get("target") == tgt["name"]
    if task == "classification" and not with_target:  # 점검이 다른 타겟 기준이면 여기서 따로 (수치 0/1 타겟도 values로)
        counts = sorted([t["count"] for t in (tgt.get("values") or tgt.get("top") or [])], reverse=True)
        if len(counts) >= 2 and counts[-1] / sum(counts) < 0.25 and tgt["unique"] <= 20:
            points.append(f"클래스 불균형이 있습니다 (가장 작은 클래스 {_pct(counts[-1] / sum(counts))}). 정확도보다 F1·재현율·AUC를 함께 보세요.")
    points += _quality_points(quality, with_target)
    # 화면(App.tsx)과 같은 기준: 분류·회귀에서 '심각' 누수·결측 누수만 기본 제외
    leak = [i["columns"][0] for i in (quality or {}).get("issues", [])
            if i["id"] in ("leakage", "missing_target") and i["level"] == "bad" and i["columns"]]
    if leak and with_target and task in ("classification", "regression"):
        points.append(f"누수 의심 열은 피처에서 기본 제외했습니다: {', '.join(f'`{c}`' for c in leak)} "
                      "(예측 시점에 알 수 있는 값이 확실하면 다시 넣으세요)")
    rec = "random_forest"
    return {"points": points, "recommended_algorithm": rec, "suggested_target": tgt["name"], "task": task}


# ---------------------------------------------------------------- 실험 해설
# 각 함수는 (결과 해석 points, 이번 결과에서 발견한 문제 issues, 해볼 만한 시도 tries)를 돌려준다.
# issues 항목: {"issue": 무엇이 문제인지, "fix": 어떻게 고칠지}
def _level(x: float, cuts: tuple, words=("매우 좋음", "좋음", "보통", "약함")) -> str:
    return next((w for c, w in zip(cuts, words) if x >= c), words[-1])


def _ml_points(algo_id: str, task: str, r: dict, hp: dict):
    m, tm, base = r["metrics"], r.get("train_metrics", {}), r.get("baseline", {})
    points, issues, tries = [], [], []
    if task == "classification":
        acc = m["accuracy"]
        points.append(f"테스트 정확도 {_pct(acc)} — 가장 많은 클래스만 찍는 기준선({_pct(base['accuracy'])})보다 "
                      f"{(acc - base['accuracy']) * 100:+.1f}%p 입니다.")
        if "roc_auc" in m:
            auc = m["roc_auc"]
            points.append(f"ROC-AUC {auc:.3f} ({_level(auc, (0.9, 0.8, 0.7))}): 양성과 음성을 순서대로 가려내는 능력입니다 (0.5 = 무작위).")
        if "f1_macro" in m:
            points.append(f"F1(macro) {m['f1_macro']:.3f}: 클래스마다 정밀도·재현율을 고르게 본 점수입니다. 정확도와 차이가 크면 작은 클래스를 놓치고 있다는 뜻입니다.")
        gap = tm.get("accuracy", acc) - acc
    else:
        r2 = m["r2"]
        points.append(f"테스트 R² {r2:.3f} ({_level(r2, (0.8, 0.6, 0.3))}) — 타겟 변동의 {_pct(max(r2, 0))}를 설명합니다.")
        if base.get("rmse"):
            points.append(f"RMSE {m['rmse']:.4g}: 평균만 예측했을 때({base['rmse']:.4g})보다 오차가 "
                          f"{_pct(1 - m['rmse'] / base['rmse'])} 줄었습니다." + (f" 평균 절대 오차(MAE)는 {m['mae']:.4g}입니다." if "mae" in m else ""))
        gap = tm.get("r2", r2) - r2
    if r.get("coef_nonzero"):
        nz = r["coef_nonzero"]
        if nz["nonzero"] < nz["total"]:
            points.append(f"규제로 계수 {nz['total'] - nz['nonzero']}개가 0이 되어 {nz['nonzero']}/{nz['total']}개 변수만 남았습니다 (L1이 덜 중요한 변수를 골라냄).")
    lc = (r.get("plots") or {}).get("loss_curve")
    if lc:
        n_ep, max_it = len(lc["loss"]), int(hp.get("max_iter") or hp.get("epochs") or 0)
        if max_it and n_ep >= max_it:
            issues.append({"issue": f"최대 반복 수({max_it})까지 학습하고도 멈추지 않았습니다 → 아직 덜 학습(수렴 전)됐을 수 있습니다.",
                           "fix": f"최대 반복(에포크) 수를 {max_it * 2} 정도로 늘리거나 학습률을 높여 보세요"})
        else:
            stopped = hp.get("early_stopping") or hp.get("patience")
            points.append(f"신경망은 {n_ep}번 반복(에포크) 후 학습을 마쳤습니다" + (" (검증 점수가 더 오르지 않아 조기 종료)." if stopped else "."))
    if gap > 0.1:
        fixes = {
            "lightgbm": f"잎 수를 {max(4, int(hp.get('num_leaves', 31)) // 2)} 정도로 줄이거나 잎 최소 샘플 수를 늘리세요",
            "svm": "규제 강도 C를 낮추거나(예: 0.1~1) gamma를 줄여 경계를 부드럽게 하세요",
            "knn": f"이웃 수 k를 {int(hp.get('n_neighbors', 5)) * 2} 정도로 늘리세요",
            "decision_tree": f"최대 깊이를 {max(2, int(hp.get('max_depth', 6)) - 2)} 정도로 낮추세요",
            "xgboost": f"최대 깊이를 {max(2, int(hp.get('max_depth', 6)) - 2)}로 낮추고 학습률 0.05, 샘플링 비율 0.8을 써 보세요",
            "random_forest": "리프 최소 샘플 수를 5~10으로 늘리거나 최대 깊이를 10 정도로 제한하세요",
            "extra_trees": "리프 최소 샘플 수를 5~10으로 늘리거나 최대 깊이를 10 정도로 제한하세요",
            "gradient_boosting": f"학습률을 {max(0.01, float(hp.get('learning_rate', 0.1)) / 2):g}로 낮추고 행 샘플링을 0.8로, 트리 깊이를 {max(2, int(hp.get('max_depth', 3)) - 1)}로 줄여 보세요",
            "adaboost": "약한 분류기 개수를 줄이거나 트리 깊이를 1로 낮추세요 (잡음 데이터에 가중치가 쏠렸을 수 있음)",
            "linear_model": ("규제 방식을 Ridge나 Lasso로 바꿔 규제를 켜세요" if hp.get("penalty") == "none"
                             else f"규제 강도를 {float(hp.get('alpha', 1.0)) * 10:g} 정도로 높이세요"),
            "mlp": f"L2 규제를 {max(0.001, float(hp.get('alpha', 0.0001)) * 10):g} 정도로 높이거나 은닉층을 줄이고, 조기 종료를 켜세요",
            "naive_bayes": "피처 수를 줄이거나 분산 보정값을 높이세요",
            "tabnet": f"희소성 규제를 {float(hp.get('lambda_sparse', 0.001)) * 10:g}로 높이거나 결정 층 폭(n_d)·단계 수를 줄이세요",
            "torch_mlp": f"드롭아웃을 {min(0.5, float(hp.get('dropout', 0.1)) + 0.2):g}로 올리고 가중치 감쇠를 높이거나 은닉층을 줄이세요",
        }
        issues.append({"issue": f"학습 성능이 테스트보다 {gap * 100:.0f}%p 높습니다 → 학습 데이터를 외우는 과적합 신호입니다.",
                       "fix": fixes.get(algo_id, "모델을 단순하게(규제 강화) 하세요")})
    if algo_id == "lightgbm" and (r.get("n_train") or 0) < 4 * int(hp.get("min_child_samples", 20)):
        issues.append({"issue": f"학습 행이 {r.get('n_train')}개뿐이라 잎 최소 샘플 수({hp.get('min_child_samples')}) 때문에 트리가 거의 자라지 못합니다.",
                       "fix": "잎 최소 샘플 수를 3~5로 낮추거나, 작은 데이터에는 랜덤포레스트·선형 모델을 쓰세요"})
    n = (r.get("n_train") or 0) + (r.get("n_test") or 0)
    if algo_id in ("svm", "knn", "mlp", "gradient_boosting", "adaboost") and n > 20000:
        issues.append({"issue": f"{n:,}행은 이 모델에 큰 편이라 학습·예측이 느립니다.",
                       "fix": "데이터를 샘플링하거나 LightGBM 같은 트리 부스팅 모델을 쓰세요"})
    fi = r.get("feature_importance") or []
    if fi:
        top = ", ".join(f"`{f['feature']}`" for f in fi[:3])
        points.append(f"예측에 가장 크게 기여한 변수: {top}")
        if len(fi) >= 4 and fi[0].get("importance") and sum(f.get("importance") or 0 for f in fi) > 0:
            share = fi[0]["importance"] / sum(f.get("importance") or 0 for f in fi)
            if share > 0.6:
                issues.append({"issue": f"`{fi[0]['feature']}` 하나가 중요도의 {_pct(share)}를 차지합니다 → 타겟 정보가 새어 들어간(누수) 변수인지 확인이 필요합니다.",
                               "fix": "그 변수가 예측 시점에 실제로 알 수 있는 값인지 확인하고, 빼고 다시 실행해 보세요"})
    nxt = {"decision_tree": "랜덤포레스트", "random_forest": "XGBoost", "xgboost": "LightGBM", "lightgbm": "XGBoost",
           "svm": "랜덤포레스트", "knn": "SVM", "extra_trees": "랜덤포레스트", "gradient_boosting": "LightGBM",
           "adaboost": "그래디언트 부스팅", "naive_bayes": "규제 로지스틱 회귀", "linear_model": "랜덤포레스트",
           "mlp": "심층 신경망(PyTorch)", "torch_mlp": "XGBoost", "tabnet": "LightGBM"}.get(algo_id, "랜덤포레스트")
    tries.append(f"같은 설정으로 {nxt}와(과) 비교 — 실험 비교 탭에서 나란히 볼 수 있습니다")
    return points, issues, tries


def _glm_points(algo_id: str, r: dict, hp: dict):
    points, issues, tries = [], [], []
    ms = r.get("model_stats", {})
    coefs = [c for c in r.get("coefficients", []) if c["term"] != "const"]
    sig = sorted((c for c in coefs if c["p_value"] < 0.05), key=lambda c: c["p_value"])
    if algo_id == "ols":
        r2 = r["metrics"]["r2"]
        points.append(f"테스트 R² {r2:.3f} ({_level(r2, (0.8, 0.6, 0.3))}) — 학습 데이터 R² {ms.get('r2', 0):.3f}, 수정 R² {ms.get('adj_r2', 0):.3f}")
        for c in sig[:4]:
            d = "증가" if c["coef"] > 0 else "감소"
            points.append(f"`{c['term']}`이(가) 1 늘 때 타겟이 평균 {abs(c['coef']):.4g} {d} (p={c['p_value']:.3g})")
        if ms.get("r2", 0) - r2 > 0.1:
            issues.append({"issue": f"학습 R²({ms.get('r2', 0):.3f})가 테스트보다 크게 높습니다 → 피처가 많거나 이상치에 끌려간 모델일 수 있습니다.",
                           "fix": "유의하지 않은 피처를 빼고 다시 비교하세요"})
        if hp.get("cov_type") == "nonrobust":
            tries.append("잔차 그림에서 깔때기 모양(이분산)이 보이면 표준오차를 HC3로 바꿔 보기")
        tries.append("비선형 관계가 의심되면 머신러닝 파트의 랜덤포레스트와 성능 비교")
    else:
        m, base = r["metrics"], r.get("baseline", {})
        acc = m["accuracy"]
        lift = f" — 기준선({_pct(base['accuracy'])})보다 {(acc - base['accuracy']) * 100:+.1f}%p" if "accuracy" in base else ""
        points.append(f"테스트 정확도 {_pct(acc)}{lift}")
        if "roc_auc" in m:
            points.append(f"ROC-AUC {m['roc_auc']:.3f} ({_level(m['roc_auc'], (0.9, 0.8, 0.7))}): 양성과 음성을 순서대로 가려내는 능력입니다.")
        pos = (r.get("classes") or ["", "양성"])[1]
        for c in sig[:4]:
            if "odds_ratio" in c:
                points.append(f"`{c['term']}` 1 증가 → '{pos}' 오즈 {c['odds_ratio']:.3g}배 (p={c['p_value']:.3g})")
            else:
                d = "높아짐" if c["coef"] > 0 else "낮아짐"
                points.append(f"`{c['term']}`이(가) 클수록 '{pos}' 확률이 {d} (p={c['p_value']:.3g})")
        tries.append("임계값을 0.3~0.4로 바꿔 정밀도·재현율 균형 보기 (불균형 데이터라면 특히)")
        tries.append("랜덤포레스트·XGBoost와 비교해 비선형 관계가 있는지 확인")
    if not sig:
        points.append("유의수준 5%에서 유의한 계수가 없습니다.")
    big = [c for c in coefs if abs(c.get("coef", 0)) > 1e4 or (c.get("std_err") or 0) > 1e3]
    if big:
        issues.append({"issue": f"`{big[0]['term']}` 등의 계수·표준오차가 비정상적으로 큽니다 → 다중공선성이나 완전 분리가 의심됩니다.",
                       "fix": "서로 비슷한 피처나 타겟을 거의 완벽히 가르는 피처를 빼 보세요"})
    return points, issues, tries


def _ttest_points(r: dict):
    t, m = r["test"], r["metrics"]
    g1, g2 = t["group_stats"]
    d = abs(m["cohens_d"])
    size = _level(d, (0.8, 0.5, 0.2), ("큰", "중간", "작은", "매우 작은"))
    points = [
        f"`{g1['group']}` 평균 {g1['mean']:.4g} (n={g1['n']}) vs `{g2['group']}` 평균 {g2['mean']:.4g} (n={g2['n']})",
        f"t = {m['t']:.3f}, 자유도 {m['df']:.1f}, p = {m['p_value']:.4g} → "
        + ("유의수준 {:.0%}에서 두 그룹 평균이 다르다고 볼 수 있습니다.".format(t["alpha"]) if t["reject"]
           else "유의수준 {:.0%}에서 차이가 있다고 말할 근거가 부족합니다.".format(t["alpha"])),
        f"효과크기 Cohen's d = {m['cohens_d']:.3f} ({size} 효과)",
    ]
    issues, tries = [], ["Mann-Whitney U 검정으로 결론이 같은지 확인"]
    if min(g1["n"], g2["n"]) < 30:
        issues.append({"issue": f"작은 그룹의 표본이 {min(g1['n'], g2['n'])}개라 정규성 가정에 민감합니다.",
                       "fix": "Mann-Whitney U 검정으로 함께 확인하세요"})
    if t["reject"] and d < 0.2:
        issues.append({"issue": "통계적으로는 유의하지만 효과크기가 매우 작습니다 → 실질적으로 의미 있는 차이인지 따져 봐야 합니다.",
                       "fix": "평균 차이를 실제 단위로 해석해 보세요"})
    return points, issues, tries


def _anova_points(r: dict, hp: dict):
    t, m = r["test"], r["metrics"]
    stats = sorted(t["group_stats"], key=lambda g: -g["mean"])
    eta = m["eta_squared"]
    size = _level(eta, (0.14, 0.06, 0.01), ("큰", "중간", "작은", "매우 작은"))
    name = "F 검정" if hp.get("equal_var", True) else "Welch ANOVA"
    what = f"`{r['value_name']}` 변동" if r.get("value_name") else "전체 변동"
    points = [
        f"그룹 {len(stats)}개 평균: " + ", ".join(f"`{g['group']}` {g['mean']:.4g} (n={g['n']})" for g in stats[:6]),
        f"{name}: F({m['df_num']:.0f}, {m['df_denom']:.1f}) = {m['F']:.3f}, p = {m['p_value']:.4g} → "
        + ("적어도 한 그룹의 평균이 다르다고 볼 수 있습니다." if t["reject"] else "그룹 평균이 다르다고 말할 근거가 부족합니다."),
        f"효과크기 eta² = {eta:.3f} ({size} 효과): 그룹이 {what}의 {_pct(eta)}를 설명합니다.",
    ]
    sig = [p for p in t.get("posthoc") or [] if p["p_adj"] < t["alpha"]]
    if t["reject"] and sig:
        points.append("Tukey 사후검정에서 차이가 유의한 쌍: " + ", ".join(f"`{p['pair']}` (차이 {p['diff']:+.4g}, " + ("p < 1e-12)" if p['p_adj'] < 1e-12 else f"p={p['p_adj']:.3g})") for p in sig[:5]))
    elif t["reject"]:
        points.append("전체 검정은 유의하지만 Tukey 사후검정에서 유의한 쌍은 없습니다 (차이가 여러 그룹에 고르게 퍼져 있음).")
    issues, tries = [], []
    sds = [g["sd"] for g in stats if g["sd"]]
    if hp.get("equal_var", True) and sds and max(sds) / min(sds) > 2:
        issues.append({"issue": "그룹 표준편차가 2배 넘게 차이 나 등분산 가정이 맞지 않습니다.",
                       "fix": "등분산 가정을 끄고 Welch ANOVA로 다시 확인하세요"})
    if min(g["n"] for g in stats) < 15:
        issues.append({"issue": f"가장 작은 그룹의 표본이 {min(g['n'] for g in stats)}개라 정규성 가정에 민감합니다.",
                       "fix": "순위 기반 검정(Kruskal-Wallis)도 고려하세요"})
    tries.append("등분산 가정을 바꿔(F ↔ Welch) 결론이 유지되는지 확인")
    return points, issues, tries


def _mwu_points(r: dict):
    t, m = r["test"], r["metrics"]
    g1, g2 = t["group_stats"]
    rb = m["rank_biserial"]
    size = _level(abs(rb), (0.5, 0.3, 0.1), ("큰", "중간", "작은", "매우 작은"))
    points = [
        f"`{g1['group']}` 중앙값 {g1['median']:.4g} (n={g1['n']}) vs `{g2['group']}` 중앙값 {g2['median']:.4g} (n={g2['n']})",
        f"U = {m['U']:.1f}, p = {m['p_value']:.4g} → "
        + ("두 그룹 값의 크기(순위)가 다르다고 볼 수 있습니다." if t["reject"] else "두 그룹 값의 크기가 다르다고 말할 근거가 부족합니다."),
        f"효과크기 순위이연 상관 = {rb:+.3f} ({size} 효과). "
        + (f"`{g1['group']}` 쪽 값이 더 큰 경향입니다." if rb > 0 else f"`{g2['group']}` 쪽 값이 더 큰 경향입니다." if rb < 0 else ""),
    ]
    return points, [], ["분포가 정규에 가깝다면 평균을 비교하는 t-검정과 결과를 나란히 비교"]


MAIN_METRIC = {"classification": ("roc_auc", "accuracy"), "regression": ("r2",)}
METRIC_NAME = {"roc_auc": "ROC-AUC", "accuracy": "정확도", "r2": "R²"}


# ---------------------------------------------------------------- 비지도학습 (군집 · 이상치)
SIL_WORDS = ("뚜렷하게 구분됨", "어느 정도 구분됨", "약하게 구분됨 (군집이 겹침)")


def _sil_level(s: float) -> str:
    return SIL_WORDS[0] if s >= 0.5 else SIL_WORDS[1] if s >= 0.25 else SIL_WORDS[2]


def _describe_group(r: dict, gi: int, top: int = 3) -> str:
    """군집(또는 이상치 묶음) gi가 전체 평균과 가장 다른 변수 몇 개: 'income 높음(+1.2σ), age 낮음(−0.8σ)'."""
    prof = r.get("profile") or {}
    rows = [(f["feature"], f["z"][gi]) for f in prof.get("numeric", []) if f["z"][gi] is not None]
    rows = sorted((x for x in rows if abs(x[1]) >= 0.3), key=lambda x: -abs(x[1]))[:top]
    parts = [f"`{f}` {'높음' if z > 0 else '낮음'}({z:+.1f}σ)" for f, z in rows]
    for c in prof.get("categorical", [])[:3]:
        t = c["top"][gi]
        if t and t["share"] >= 0.7 and len(parts) < top + 1:
            parts.append(f"`{c['feature']}`={t['value']} {_pct(t['share'])}")
    return ", ".join(parts) if parts else "전체 평균과 비슷함"


def _cluster_points(algo_id: str, r: dict, hp: dict):
    m, prof = r["metrics"], r.get("profile") or {}
    points, issues, tries = [], [], []
    k, n = m.get("n_clusters", 0), r.get("n_rows") or 0
    sil = m.get("silhouette")
    if sil is not None:
        points.append(f"실루엣 점수 {sil:.3f} — 군집이 {_sil_level(sil)} (1에 가까울수록 자기 군집과 가깝고 다른 군집과 멂, 0 근처면 경계가 겹침).")
    if "davies_bouldin" in m:
        points.append(f"Davies-Bouldin {m['davies_bouldin']:.3f} (작을수록 군집이 촘촘하고 서로 떨어져 있음), "
                      f"Calinski-Harabasz {m['calinski_harabasz']:.1f} (클수록 좋음).")
    sizes = dict(zip(prof.get("groups", []), prof.get("sizes", [])))
    real = {g: c for g, c in sizes.items() if g != "-1"}
    if real:
        points.append("군집 크기: " + ", ".join(f"{g}번 {c:,}행({_pct(c / n)})" for g, c in real.items()) + ".")
        for gi, g in enumerate(prof["groups"]):
            if g != "-1" and gi < 8:
                points.append(f"군집 {g}: {_describe_group(r, gi)}")
        small = [g for g, c in real.items() if c / n < 0.03]
        if small and len(real) > 2:
            issues.append({"issue": f"아주 작은 군집이 있습니다 ({', '.join(f'{g}번' for g in small)}: 3% 미만) → 이상치 몇 개가 따로 묶였을 수 있습니다.",
                           "fix": "군집 수를 줄이거나, 이상치 탐지로 먼저 걸러 낸 뒤 군집화하세요"})
        big = max(real.values())
        if len(real) >= 2 and big / n > 0.8:
            issues.append({"issue": f"한 군집에 {_pct(big / n)}가 몰렸습니다 → 데이터가 뚜렷이 나뉘지 않거나 변수 척도가 맞지 않을 수 있습니다.",
                           "fix": "표준화를 켜고, 군집을 가르는 데 의미 있는 변수만 골라 보세요"})
    if algo_id == "dbscan":
        noise = m.get("noise_ratio", 0)
        kd = (r.get("plots") or {}).get("kdist") or {}
        sug = kd.get("suggest")
        if k <= 1:
            issues.append({"issue": f"군집이 {k}개만 나왔습니다 → eps가 너무 커서 모두 합쳐졌거나 너무 작아 대부분 잡음입니다.",
                           "fix": f"k-거리 그래프가 꺾이는 eps ≈ {sug:.3g}로 바꿔 보세요" if sug else "eps를 바꿔 보세요"})
        if noise > 0.3:
            issues.append({"issue": f"잡음(-1)이 {_pct(noise)}로 많습니다 → eps가 작거나 최소 이웃 수가 큽니다.",
                           "fix": f"eps를 {sug:.3g} 근처로 키우거나 최소 이웃 수를 줄이세요" if sug and sug > hp.get("eps", 0) else "eps를 키우거나 최소 이웃 수를 줄이세요"})
        elif noise:
            points.append(f"어느 군집에도 속하지 않는 잡음이 {_pct(noise)}입니다 (DBSCAN은 이들을 이상치로 남김).")
        if sug and not (0.6 <= hp.get("eps", sug) / sug <= 1.6):
            tries.append(f"eps를 k-거리 그래프가 꺾이는 {sug:.3g} 근처로 바꿔 다시 실행")
    scan = (r.get("plots") or {}).get("k_scan")
    if scan and any(v is not None for v in scan["silhouette"]):
        best_k, best_s = max(((kk, s) for kk, s in zip(scan["k"], scan["silhouette"]) if s is not None), key=lambda x: x[1])
        cur = hp.get("n_clusters") or hp.get("n_components")
        if "bic" in scan:
            bic_k = scan["k"][min(range(len(scan["bic"])), key=lambda i: scan["bic"][i])]
            points.append(f"분포 수별 BIC(낮을수록 좋음)는 {bic_k}개에서 가장 낮고, 실루엣은 {best_k}개에서 가장 높습니다.")
            if cur not in (bic_k, best_k):
                tries.append(f"분포 수를 {bic_k}(BIC 최저) 또는 {best_k}(실루엣 최고)로 바꿔 비교")
        else:
            points.append(f"군집 수 2~{scan['k'][-1]}를 비교하면 실루엣이 k = {best_k}에서 가장 높습니다 ({best_s:.3f}).")
            if cur != best_k and sil is not None and best_s - sil > 0.03:
                tries.append(f"군집 수를 {best_k}로 바꿔 다시 실행 (실루엣 {sil:.3f} → {best_s:.3f})")
    if "ari" in m:
        ref = (r.get("reference") or {}).get("column", "정답")
        lvl = "거의 일치" if m["ari"] >= 0.8 else "꽤 일치" if m["ari"] >= 0.5 else "부분적으로 일치" if m["ari"] >= 0.2 else "거의 무관"
        points.append(f"정답 열 `{ref}`과(와) 비교: ARI {m['ari']:.3f}, NMI {m['nmi']:.3f} → 찾은 군집이 실제 구분과 {lvl}합니다"
                      + (" (정답을 쓰지 않고도 같은 구조를 찾아냈습니다)." if m["ari"] >= 0.5 else "."))
    tries.append("[새 데이터셋으로 불러오기]로 군집 번호가 붙은 데이터를 불러와, 군집을 타겟으로 의사결정나무를 학습해 군집 규칙 설명하기")
    nxt = {"kmeans": "가우시안 혼합(GMM)", "gmm": "K-평균", "hierarchical": "K-평균", "dbscan": "K-평균"}[algo_id]
    tries.append(f"같은 피처로 {nxt}와(과) 비교 — 실험 비교 탭에서 지표를 나란히 볼 수 있습니다")
    return points, issues, tries


def _anomaly_points(algo_id: str, r: dict, hp: dict):
    m, prof = r["metrics"], r.get("profile") or {}
    points, issues, tries = [], [], []
    oc = (r.get("plots") or {}).get("outlier_columns")
    if algo_id == "stat_outlier":
        rule = (f"사분위 울타리(Q1 − {hp.get('iqr_k')}·IQR ~ Q3 + {hp.get('iqr_k')}·IQR)" if hp.get("method", "iqr") == "iqr"
                else f"{'평균' if hp.get('method') == 'zscore' else '중앙값'} ± {hp.get('z_threshold')} × {'표준편차' if hp.get('method') == 'zscore' else '로버스트 표준편차(MAD)'}")
        points.append(f"{m['n_anomalies']:,}행({_pct(m['anomaly_rate'])})이 어느 한 열이라도 {rule}를 벗어나 이상치로 표시됐습니다.")
    elif algo_id == "mahalanobis":
        points.append(f"{m['n_anomalies']:,}행({_pct(m['anomaly_rate'])})의 마할라노비스 거리²이 카이제곱 분포의 {hp.get('quantile')} 분위를 넘어 이상치로 표시됐습니다 — "
                      + ("중심·공분산은 가장 촘촘한 절반의 행으로 로버스트하게(MCD) 추정했습니다." if hp.get("robust", True)
                         else "중심·공분산은 모든 행으로 추정했습니다 (이상치가 많으면 이상치가 자기를 가릴 수 있음)."))
        q = hp.get("quantile") or 0.975
        if m["anomaly_rate"] > 3 * (1 - q) + 0.01:
            points.append(f"정상 데이터가 정규분포라면 약 {_pct(1 - q)}만 표시돼야 하는데 그보다 많습니다 → 실제 이상이 많거나, 분포가 꼬리가 두껍거나 여러 무리로 나뉘어 있습니다.")
    else:
        points.append(f"{m['n_anomalies']:,}행({_pct(m['anomaly_rate'])})을 이상치로 표시했습니다 — 이상치 비율(contamination) {hp.get('contamination')} 설정에 따라 "
                      "점수가 높은 순서로 잘랐습니다.")
    if oc and m["n_anomalies"]:
        tot = sorted(((h + lo, f, h, lo) for f, h, lo in zip(oc["features"], oc["high"], oc["low"]) if h + lo), reverse=True)[:3]
        if tot:
            what = "기준을 벗어난 값이 많은 열" if oc.get("kind") == "column" else "이상치마다 거리에 가장 크게 기여한 변수"
            points.append(f"{what}: " + ", ".join(f"`{f}`({h}개 높음·{lo}개 낮음)" for _, f, h, lo in tot) + ".")
    if m["n_anomalies"] == 0 and oc is not None:
        issues.append({"issue": "기준을 넘는 행이 없습니다 → 데이터에 뚜렷한 이상이 없거나 기준이 너무 엄격합니다.",
                       "fix": "기준값(k·z·분위)을 낮춰 보세요"})
    elif m["n_anomalies"] == 0:
        issues.append({"issue": "이상치가 하나도 표시되지 않았습니다 → 상위 점수가 모두 같아(같은 값을 가진 행이 많음) 기준선을 넘는 행이 없습니다.",
                       "fix": "연속형 피처를 더 넣거나, LOF라면 이웃 수를 늘리세요. 아이솔레이션 포레스트와 비교해 보세요"})
    if prof.get("groups"):
        points.append(f"이상치의 특징: {_describe_group(r, 0)}.")
    if "roc_auc" in m:
        ref = r.get("reference") or {}
        auc = m["roc_auc"]
        points.append(f"정답 열 `{ref.get('column')}`(= {ref.get('positive')}을 이상으로 봄, {ref.get('n_positive')}행)과 비교: "
                      f"ROC-AUC {auc:.3f} ({_level(auc, (0.9, 0.8, 0.7))}) — 이상 점수가 실제 이상을 위로 올리는 능력입니다.")
        points.append(f"표시한 이상치 중 실제 이상 비율(정밀도) {_pct(m['precision'])}, 실제 이상 중 잡아낸 비율(재현율) {_pct(m['recall'])}.")
        true_rate = (ref.get("n_positive") or 0) / max(r.get("n_rows") or 1, 1)
        knob = "기준값(k·z·분위)" if oc is not None else "이상치 비율(contamination)"
        if true_rate and abs(m["anomaly_rate"] - true_rate) / true_rate > 0.5:
            tries.append(f"표시 비율이 실제 이상 비율({true_rate:.3g})에 가깝도록 {knob}을 바꿔 다시 실행")
        if m["recall"] < 0.5 and auc >= 0.8:
            issues.append({"issue": "점수 순위는 좋은데(AUC 높음) 재현율이 낮습니다 → 기준이 너무 엄격해 실제 이상을 많이 놓쳤습니다.",
                           "fix": f"{knob}을 {'낮추세요' if oc is not None else '높이세요'}"})
        elif auc < 0.7:
            issues.append({"issue": f"AUC {auc:.3f}로 실제 이상을 잘 가려내지 못합니다 → 이상이 지금 피처로는 드러나지 않거나 방법이 맞지 않습니다.",
                           "fix": "이상과 관련 있을 피처를 추가하거나 다른 탐지 방법과 비교하세요"})
    tries.append("이상 점수 상위 행을 직접 살펴보고 실제로 이상한지 확인하기 (결과 요약의 표)")
    if algo_id == "stat_outlier":
        tries.append("같은 피처로 마할라노비스 거리와 비교 — 각 값은 정상인데 조합이 이상한 행을 찾습니다")
    elif algo_id == "mahalanobis":
        tries.append("같은 피처로 통계적 이상치(IQR)와 비교 — 조합 때문에만 잡힌 행이 무엇인지 봅니다")
        tries.append(f"로버스트 추정을 {'끄고' if hp.get('robust', True) else '켜고'} 다시 실행해 이상치가 자기를 가리는 효과 확인")
    else:
        tries.append(f"같은 비율로 {'LOF' if algo_id == 'isolation_forest' else '아이솔레이션 포레스트'}와 비교")
    return points, issues, tries


def _tsa_points(r: dict, hp: dict):
    m, t = r["metrics"], r["tsa"]
    points, issues, tries = [], [], []
    n, k = r.get("n_rows") or 0, int(m["n_anomalies"])
    points.append(f"STL로 시계열을 추세 + 계절(주기 {t.get('period')}) + 나머지로 나누고, 나머지의 로버스트 z가 ±{hp.get('threshold')}를 넘는 {k:,}시점을 이상으로 표시했습니다"
                  + (" (로버스트 분해: 튀는 시점이 추세·계절을 끌고 가지 않게 가중치를 낮춰 반복)." if hp.get("robust", True) else "."))
    if k:
        points.append(f"높게 튄 시점 {int(m['n_up'])}개, 낮게 튄 시점 {int(m['n_down'])}개 — 결과 요약의 표에서 각 시점의 실제 값과 '평소라면' 값(추세 + 계절)의 차이를 보세요.")
    ss, ts = m["seasonal_strength"], m["trend_strength"]
    points.append(f"계절 세기 {ss:.2f}, 추세 세기 {ts:.2f} (0~1, 나머지에 비해 그 성분이 얼마나 뚜렷한지).")
    if ss < 0.3:
        issues.append({"issue": f"계절 세기가 {ss:.2f}로 약합니다 → 고른 주기({t.get('period')})의 반복 패턴이 데이터에 거의 없어, 분해가 이상 탐지에 큰 도움이 되지 않습니다.",
                       "fix": "계절 주기를 다른 값으로 바꾸거나, 통계적 이상치(IQR)를 쓰세요"})
    rate = m["anomaly_rate"]
    if rate > 0.05:
        issues.append({"issue": f"이상 비율이 {_pct(rate)}로 높습니다 → 나머지의 꼬리가 두껍거나, 값이 커질수록 계절 변동 폭이 커지는(곱셈형) 시계열이라 큰 값 구간의 나머지가 큽니다.",
                       "fix": "로그 변환을 켜거나 이상 기준을 높이세요" if not hp.get("log") else "이상 기준을 높이세요"})
    elif k == 0:
        issues.append({"issue": "기준을 넘는 시점이 없습니다 → 뚜렷하게 튄 시점이 없거나 기준이 너무 엄격합니다.", "fix": "이상 기준을 3 정도로 낮춰 보세요"})
    if not hp.get("log"):
        tries.append("로그 변환을 켜고 다시 실행 — 값이 커질수록 변동도 커지는 시계열에서는 비율로 튄 시점을 더 공정하게 찾습니다")
    tries.append("이상 기준을 3과 5로 바꿔 표시되는 시점 비교")
    if hp.get("robust", True):
        tries.append("로버스트 분해를 끄고 다시 실행해, 이상값이 추세·계절 모양을 끌고 가는 효과 확인")
    return points, issues, tries


def _top_loadings(feats: list, vals: list, j: int, top: int = 4, cut: float = 0.3) -> str:
    rows = sorted(((f, v[j]) for f, v in zip(feats, vals) if abs(v[j]) >= cut), key=lambda x: -abs(x[1]))[:top]
    return ", ".join(f"`{f}`({v:+.2f})" for f, v in rows) or "크게 묶인 변수 없음"


def _reduction_points(algo_id: str, r: dict, hp: dict):
    m, red = r["metrics"], r.get("reduction") or {}
    lo = (r.get("plots") or {}).get("loadings") or {}
    points, issues, tries = [], [], []
    k = m.get("n_components", 2)
    if algo_id == "pca":
        ev = red.get("explained") or []
        points.append(f"주성분 {k}개가 전체 분산의 {_pct(m['explained_variance'])}를 설명합니다 ("
                      + ", ".join(f"PC{j + 1} {_pct(v)}" for j, v in enumerate(ev[:5])) + ").")
        need = m.get("components_for_80")
        if need:
            points.append(f"누적 80%를 설명하려면 주성분 {need}개가 필요합니다 (원-핫 후 변수 {r.get('n_encoded')}개 중).")
            if k < need and m["explained_variance"] < 0.7:
                tries.append(f"주성분 수를 {need}로 늘려 누적 80%를 설명하게 다시 실행")
        if m.get("pc1_variance", 0) > 0.6:
            points.append(f"PC1 하나가 {_pct(m['pc1_variance'])}를 차지합니다 → 변수들이 한 방향으로 강하게 함께 움직입니다 (전반적인 크기·수준 같은 축).")
        if m["explained_variance"] < 0.5 and k <= 3:
            issues.append({"issue": f"주성분 {k}개로 분산의 {_pct(m['explained_variance'])}만 설명합니다 → 변수들이 서로 독립적이라 소수의 축으로 요약하기 어렵습니다.",
                           "fix": "주성분 수를 늘리거나, 휘어진 구조라면 t-SNE 지도와 비교하세요"})
        for j, c in enumerate((lo.get("components") or [])[:3]):
            points.append(f"{c}에 크게 기여하는 변수: {_top_loadings(lo['features'], lo['values'], j)}")
    elif algo_id == "factor_analysis":
        kmo = m.get("kmo", 0)
        lvl = "매우 좋음" if kmo >= 0.8 else "괜찮음" if kmo >= 0.7 else "보통" if kmo >= 0.6 else "약함" if kmo >= 0.5 else "부적합"
        points.append(f"공통 요인 {k}개가 전체 분산의 {_pct(m['explained_variance'])}를 설명합니다 ("
                      + ", ".join(f"요인{j + 1} {_pct(v)}" for j, v in enumerate((red.get("explained") or [])[:5])) + ").")
        points.append(f"KMO {kmo:.3f} ({lvl}) — 변수들의 상관이 공통 요인으로 묶일 만한지 보는 지표입니다 (0.6 이상이면 요인분석에 적합).")
        if kmo < 0.6:
            issues.append({"issue": f"KMO가 {kmo:.2f}로 낮습니다 → 변수 사이 상관이 대부분 특정 두 변수끼리의 관계라 공통 요인으로 묶이지 않습니다.",
                           "fix": "다른 변수와 상관이 거의 없는 변수를 빼고 다시 실행하세요"})
        if m.get("bartlett_p", 0) > 0.05:
            issues.append({"issue": f"Bartlett 구형성 검정 p = {m['bartlett_p']:.3g} → 변수들이 서로 거의 상관이 없어 요인분석이 의미가 없습니다.",
                           "fix": "서로 관련 있을 변수들(같은 개념을 재는 문항)만 고르세요"})
        fp = m.get("fit_p_value")
        if fp is not None:
            if fp >= 0.05:
                points.append(f"적합도 검정 p = {fp:.3g} → 요인 {k}개로 변수 간 상관을 충분히 설명합니다.")
            else:
                points.append(f"적합도 검정 p = {fp:.3g} → 통계적으로는 요인 {k}개로 부족하다고 나옵니다. 표본이 크면 작은 차이도 유의해지므로 "
                              f"잔차 상관 RMSR {m['rmsr']:.3f}({'작아 실질적으로는 괜찮음' if m['rmsr'] <= 0.05 else '아직 큼'})도 함께 보세요.")
                if m["rmsr"] > 0.05:
                    tries.append(f"요인 수를 {k + 1}개로 늘려 적합도(p-value·RMSR)가 나아지는지 확인")
        for j, c in enumerate((lo.get("components") or [])[:5]):
            points.append(f"{c}에 묶인 변수: {_top_loadings(lo['features'], lo['values'], j, cut=0.4)}")
        feats, uq, com = red.get("features") or [], red.get("uniqueness") or [], red.get("communality") or []
        heywood = [f for f, u in zip(feats, uq) if u <= 0.006]
        if heywood:
            issues.append({"issue": f"고유분산이 하한(0.005)에 닿은 변수가 있습니다 ({', '.join(heywood[:5])}) → 요인이 너무 많거나 그 변수가 다른 변수와 거의 같습니다 (Heywood 사례).",
                           "fix": "요인 수를 줄이거나 거의 중복인 변수를 빼세요"})
        weak = [f for f, c in zip(feats, com) if c < 0.2]
        if weak:
            points.append(f"공통 요인과 거의 관계없는 변수(공통성 0.2 미만): {', '.join(f'`{f}`' for f in weak[:6])} — 빼고 다시 실행해 볼 만합니다.")
    elif algo_id == "ica":
        kurt = m.get("mean_abs_kurtosis", 0)
        points.append(f"독립성분 {k}개가 전체 분산의 {_pct(m['explained_variance'])}를 담고 있습니다 (백색화한 주성분 {k}개의 공간을 회전해 찾음).")
        points.append(f"성분들의 평균 |첨도| {kurt:.2f} → "
                      + ("정규분포와 뚜렷이 다른 신호를 분리했습니다 (뾰족하거나 납작한 분포 = 독립 신호의 특징)." if kurt >= 1 else
                         "어느 정도 비정규적인 신호입니다." if kurt >= 0.3 else "정규분포에 가까워 독립 신호가 뚜렷하지 않습니다."))
        if kurt < 0.3:
            issues.append({"issue": f"성분들의 평균 |첨도|가 {kurt:.2f}로 정규분포에 가깝습니다 → 독립 신호로 분리한 의미가 약하고, PCA 축을 임의로 돌린 것과 비슷합니다.",
                           "fix": "PCA를 쓰거나 성분 수를 바꿔 보세요"})
        for j, c in enumerate((lo.get("components") or [])[:5]):
            points.append(f"{c} 성분과 관계가 큰 변수: {_top_loadings(lo['features'], lo['values'], j)}")
        tries.append(f"성분 수를 {k + 1}개로 늘려 새 신호가 분리되는지 확인 (첨도가 0에 가까운 성분은 잡음일 가능성)")
    elif algo_id == "nmf":
        re_, sp = m.get("relative_error", 0), m.get("sparsity", 0)
        points.append(f"부품(성분) {k}개로 평균 대비 변동의 {_pct(max(m['explained_variance'], 0))}를 복원합니다 (재구성 오차 비율 {re_:.3f}).")
        points.append(f"희소성 {_pct(sp)} — 성분 구성 중 0에 가까운 몫입니다. 클수록 부품마다 소수 변수에 집중해 이름 붙이기 쉽습니다.")
        for j, c in enumerate((lo.get("components") or [])[:6]):
            points.append(f"{c} 부품을 이루는 주요 변수: {_top_loadings(lo['features'], lo['values'], j, cut=0.3)}")
        if re_ > 0.6:
            issues.append({"issue": f"재구성 오차 비율이 {re_:.2f}로 큽니다 → 부품 {k}개로는 데이터의 상당 부분을 설명하지 못합니다.",
                           "fix": "성분 수를 늘리거나, 열마다 최댓값으로 나누기 설정을 바꿔 보세요"})
        tries.append(f"성분 수를 {max(1, k - 1)}·{k + 1}개로 바꿔 재구성 오차 비율이 얼마나 줄어드는지 비교")
    else:
        points.append(f"KL 발산 {m.get('kl_divergence', 0):.3f} — 원래 공간의 이웃 확률과 지도의 이웃 확률 차이입니다 (작을수록 잘 맞춤, 같은 데이터에서 설정끼리 비교할 때 씀).")
        points.append("t-SNE 지도에서는 **가까운 이웃 관계만** 믿을 수 있습니다. 덩어리 사이의 거리와 덩어리 크기는 의미가 없습니다.")
        tries.append(f"퍼플렉서티를 {max(5, hp.get('perplexity', 30) // 3)}·{min(100, hp.get('perplexity', 30) * 2)}로 바꿔 같은 덩어리가 유지되는지 확인")
    tw = m.get("trustworthiness")
    if tw is not None:
        tl = "매우 잘 보존" if tw >= 0.95 else "잘 보존" if tw >= 0.9 else "어느 정도 보존" if tw >= 0.8 else "많이 흐트러짐"
        points.append(f"이웃 보존도 {tw:.3f} — 줄인 공간에서 가까운 5개 이웃이 원래 공간에서도 가까웠는지 ({tl}; 1 = 완벽, 0.5 근처 = 무작위).")
        if tw < 0.8:
            issues.append({"issue": f"이웃 보존도가 {tw:.2f}로 낮습니다 → {k}차원으로 줄이면서 원래의 이웃 관계가 많이 흐트러졌습니다.",
                           "fix": "차원 수를 늘리거나 t-SNE처럼 이웃 보존에 맞춘 방법을 쓰세요" if algo_id != "tsne" else "퍼플렉서티를 바꾸거나 반복 수를 늘리세요"})
    if "ref_silhouette" in m:
        ref = (r.get("reference") or {}).get("column", "정답")
        s = m["ref_silhouette"]
        points.append(f"정답 열 `{ref}`의 그룹이 줄인 공간에서 갈라지는 정도(실루엣) {s:.3f} → "
                      + ("또렷이 갈라집니다." if s >= 0.5 else "어느 정도 갈라집니다." if s >= 0.25 else "약하게 갈라지지만 많이 겹칩니다." if s >= 0.1
                         else "거의 갈라지지 않습니다 (이 축들은 정답 그룹과 다른 차이를 담고 있음)." if s >= 0 else "섞여 있습니다.")
                      + " 지도에 정답 열 색을 칠해 확인하세요.")
    if algo_id != "tsne":
        tries.append("[새 데이터셋으로 불러오기]로 점수 열을 피처로 지도학습 — 변수 수를 줄여도 예측력이 유지되는지 확인")
    tries.append({"pca": "같은 피처로 t-SNE 지도와 비교 (선형으로 안 보이던 덩어리가 보이는지)",
                  "factor_analysis": "같은 피처로 PCA를 실행해 스크리 그래프로 요인 수 가늠하기",
                  "tsne": "같은 피처로 PCA 지도와 비교, 덩어리 수로 K-평균 군집 실행",
                  "ica": "같은 피처로 PCA를 실행해 축의 해석이 어떻게 다른지 비교",
                  "nmf": "같은 피처로 K-평균 군집을 실행해 부품 구성과 군집 중심을 비교"}[algo_id])
    return points, issues, tries


def _select_points(algo_id: str, task: str, r: dict, hp: dict):
    """특성 선택: 고른 피처, 전체 vs 고른 피처 성능, 점수 해석."""
    m, sel = r["metrics"], r.get("selection") or {}
    key, lab = ("accuracy", "정확도") if task == "classification" else ("r2", "R²")
    k, p = int(m.get("n_selected", 0)), int(m.get("n_features", 0))
    feats = sel.get("features") or []
    points, issues, tries = [], [], []
    chosen = sel.get("selected") or []
    points.append(f"피처 {p}개 중 {k}개를 골랐습니다" + (f": {', '.join(f'`{c}`' for c in chosen[:12])}" if chosen else " (하나도 고르지 않음)."))
    a, s = m.get(f"{key}_all"), m.get(key)
    if a is not None and s is not None:
        d = s - a
        points.append(f"같은 기준 선형 모델의 테스트 {lab}: 전체 피처 {a:.3f} → 고른 피처 {s:.3f} ({d:+.3f}).")
        if d > 0.01:
            points.append("피처를 줄였는데 오히려 좋아졌습니다 → 빠진 피처들이 예측에 잡음으로 작용했을 가능성이 큽니다.")
        elif d >= -0.01:
            points.append(f"피처를 {_pct(1 - k / p) if p else '0%'} 줄여도 성능이 거의 같습니다 → 빠진 피처는 이 모델에 거의 도움이 되지 않습니다.")
        else:
            issues.append({"issue": f"고른 피처만으로는 {lab}가 {-d:.3f} 떨어집니다 → 빠진 피처 중에도 쓸모 있는 것이 있습니다.",
                           "fix": "고를 피처 수를 늘리거나 (Lasso는 규제 세기를 줄이거나) 다른 선택 방법과 비교하세요"})
    if feats:
        label = sel.get("score_label", "점수")
        points.append(f"{label} 상위: " + ", ".join(f"`{f['name']}` {f['score']:.3g}" for f in feats[:5]))
        zero = [f["name"] for f in feats if f["score"] <= 0]
        if zero and algo_id in ("mutual_info", "permutation_select"):
            points.append(f"점수가 0 이하인 피처 (타겟과 관계가 거의 없거나, 섞어도 성능이 그대로): {', '.join(f'`{c}`' for c in zero[:8])}")
    if algo_id == "lasso_select":
        if k == 0:
            issues.append({"issue": "규제가 너무 세서 모든 계수가 0이 됐습니다.", "fix": "규제 세기를 0.01 정도로 줄이세요"})
        elif k == p:
            points.append("모든 피처가 남았습니다 → 규제가 약해 고르는 효과가 없습니다. 규제 세기를 올려 보세요.")
    if algo_id == "mutual_info":
        tries.append("같은 피처로 RFE를 실행해, 서로 비슷한 피처를 함께 고르지 않았는지 비교")
    elif algo_id == "permutation_select":
        tries.append("섞기 반복 수를 늘려 상위 피처 순위가 안정적인지 확인")
    tries.insert(0, "[피처에 적용]으로 고른 피처만 남기고 랜덤포레스트 등 다른 모델로 학습해 원래 피처와 비교")
    return points, issues, tries


def _panel_points(algo_id: str, r: dict, hp: dict):
    """여러 시계열 수요예측: 검증·백테스트 WAPE, 단순 예측 대비, 수요 유형 구성, 0으로 채운 칸, 모델별 조언. (시계열 이름은 쓰지 않음)"""
    m, pn = r["metrics"], r.get("panel") or {}
    points, issues, tries = [], [], []
    S, n_test, folds = int(m.get("n_series", 0)), r.get("n_test", 0), pn.get("folds", 1)
    bt = pn.get("backtest") or {}
    w, bw = m.get("wape"), m.get("backtest_wape")
    head = f"시계열 {S:,}개를 한꺼번에 예측했습니다. 마지막 {n_test}시점 검증: 전체 판매량 대비 {_pct(w)} 빗나감 (WAPE), RMSE {m['rmse']:.4g}"
    points.append(head + (f"; 시작점을 바꾼 백테스트 {folds}회 평균 WAPE {_pct(bw)}." if bw is not None and folds > 1 else "."))
    ws, nw = bt.get("wape") or [], bt.get("naive_wape") or []
    wins = sum(1 for a, b in zip(ws, nw) if a is not None and b is not None and a < b)
    if ws:
        points.append(f"백테스트 {len(ws)}회 중 {wins}회에서 '직전 주기 그대로' 예측보다 WAPE가 낮았습니다"
                      + (" — 시점이 바뀌어도 꾸준히 낫습니다." if wins == len(ws) else "."))
        if wins < len(ws) / 2:
            issues.append({"issue": "백테스트 절반 이상에서 단순 예측보다 못했습니다.",
                           "fix": "다른 모델(Croston ↔ 전역 LightGBM)과 비교하거나 시계열을 더 큰 단위(상품군·지역)로 묶어 보세요"})
    if len(ws) >= 2 and all(v is not None for v in ws) and max(ws) > 1.5 * min(ws):
        issues.append({"issue": f"백테스트 회차마다 WAPE가 {min(ws):.0%} ~ {max(ws):.0%}로 크게 다릅니다 → 검증 한 번의 점수만 믿기 어렵습니다.",
                       "fix": "백테스트 횟수를 늘려 평균을 보세요"})
    steps = [v for v in bt.get("by_step") or [] if v is not None]
    if len(steps) >= 4 and steps[-1] > 1.3 * steps[0]:
        points.append(f"멀리 예측할수록 오차가 커집니다: 1시점 앞 WAPE {steps[0]:.0%} → {len(steps)}시점 앞 {steps[-1]:.0%}.")
    types = pn.get("types") or {}
    if types:
        points.append("수요 유형: " + ", ".join(f"{k} {v}개" for k, v in sorted(types.items(), key=lambda kv: -kv[1])) + ".")
    lumpy = types.get("간헐", 0) + types.get("뭉텅이", 0) + types.get("판매 거의 없음", 0)
    if algo_id == "lgbm_global" and S and lumpy >= S / 2:
        tries.append("시계열 절반 이상이 간헐·뭉텅이 수요입니다 → Croston(SBA·TSB)으로도 실행해 WAPE 비교")
    if algo_id == "croston" and S and lumpy < S / 3:
        tries.append("대부분 매번 팔리는 수요입니다 → 추세·계절을 배우는 전역 LightGBM으로도 실행해 비교")
    if algo_id == "croston":
        meth = pn.get("method") or hp.get("method")
        desc = {"croston": "Croston: 판매량과 판매 간격을 따로 평활해 '시점당 평균 수요'를 예측합니다 (평평한 선).",
                       "sba": "SBA: Croston의 과대 예측 경향을 (1 − α/2)로 보정한 방식입니다 (평평한 선).",
                       "tsb": "TSB: 판매 확률을 매 시점 갱신해, 오래 안 팔린 상품은 예측이 점점 줄어듭니다 (단종 대응)."}.get(meth)
        if desc:
            points.append(desc)
        if meth != "tsb":
            tries.append("방식을 TSB로 바꿔 보기 — 오래 안 팔리는 상품이 있으면 예측을 빨리 낮춥니다")
    if algo_id == "lgbm_global":
        fi = r.get("feature_importance") or []
        if fi:
            points.append("모든 시계열을 한 모델로 학습했습니다 (시계열마다 학습 평균으로 나눠 크기를 맞춤). 가장 많이 쓴 피처: "
                          + ", ".join(f["feature"] for f in fi[:3]) + ".")
        if hp.get("objective") == "l2":
            tries.append("손실을 l1로 바꿔 보기 — 가끔 튀는 대량 주문에 덜 휘둘려 WAPE가 낮아지는 경우가 많습니다")
    filled = pn.get("filled", 0)
    if filled and S:
        share = filled / (S * (r.get("n_train", 0) + n_test) or 1)
        if share > 0.3:
            points.append(f"기록이 없는 (시계열, 시점) 칸 {filled:,}개({share:.0%})를 판매 0으로 채웠습니다 — 판매 기록만 있는 데이터라면 맞는 가정입니다.")
    if m.get("zero_share", 0) > 0.5 and algo_id == "lgbm_global":
        issues.append({"issue": f"판매 0인 칸이 {m['zero_share']:.0%}라 평균에 맞추는 모델은 작은 값을 고르게 예측하기 쉽습니다.",
                       "fix": "Croston/TSB와 비교하거나 손실을 tweedie로 바꿔 보세요"})
    if w is not None and w > 0.8:
        issues.append({"issue": f"검증 WAPE가 {w:.0%}로 큽니다 — 상품 단위 주간 수요는 원래 잡음이 큽니다.",
                       "fix": "상품군·지역 같은 더 큰 단위로 묶거나 월 단위로 모아 예측하세요"})
    return points, issues, tries


def _forecast_points(algo_id: str, r: dict, hp: dict):
    """시계열 예측: 검증 오차, 단순 예측 대비 개선, 잔차 자기상관, 계수(평활 계수) 해석, 미래 예측 요약."""
    m, fc = r["metrics"], r.get("forecast") or {}
    points, issues, tries = [], [], []
    period, n_test = fc.get("period", 1), r.get("n_test", 0)
    if algo_id == "arima" and fc.get("order"):
        o, so = fc["order"], fc.get("seasonal_order") or [0, 0, 0]
        name = f"ARIMA({o[0]},{o[1]},{o[2]})" + (f"({so[0]},{so[1]},{so[2]})[{period}]" if period > 1 else "")
        points.append(f"모형: {name}" + (" — 차수 자동 탐색(AIC 최소)으로 골랐습니다." if hp.get("auto") else "."))
    if algo_id == "sarimax" and fc.get("order"):
        o, so = fc["order"], fc.get("seasonal_order") or [0, 0, 0]
        points.append(f"모형: SARIMAX({o[0]},{o[1]},{o[2]})" + (f"({so[0]},{so[1]},{so[2]})[{period}]" if period > 1 else "")
                      + (" + 연간 주기 사인·코사인 항" if hp.get("yearly") else "") + ".")
    rmse, mae = m.get("rmse"), m.get("mae")
    head = f"마지막 {n_test}시점(검증 구간) 예측 오차: RMSE {rmse:.4g}, MAE {mae:.4g}"
    if m.get("wape") is not None:
        head += f", 전체 수요 대비 {m['wape']:.1%} 빗나감 (WAPE)"
    if m.get("mape") is not None and (m.get("wape") is None or m["mape"] < 2 * m["wape"]):
        head += f", 평균 {m['mape']:.1%} 빗나감 (MAPE)"
    points.append(head + ".")
    if m.get("wape") is not None and m.get("mape") is not None and m["mape"] >= 2 * m["wape"]:
        points.append(f"MAPE({m['mape']:.0%})가 WAPE보다 훨씬 큽니다 → 수요가 아주 적은 날(0에 가까운 날)의 작은 오차가 비율로는 크게 잡힌 것입니다. "
                      "수요예측에서는 WAPE(전체 수요 대비 오차)를 기준으로 보세요.")
    ex = fc.get("exog") or {}
    if ex.get("features"):
        points.append(f"영향 변수 {len(ex['features'])}개({', '.join(ex['features'][:8])})를 썼습니다. 검증 구간에는 실제 값을 넣었으므로 "
                      "이 점수는 '영향 변수의 미래 값을 정확히 알 때'의 정확도입니다.")
        issues.append({"issue": f"미래 예측의 영향 변수 값은 {ex.get('assumption') or '과거 평균'}으로 가정했습니다 → 실제 날씨·행사와 다르면 미래 예측은 검증 점수보다 덜 정확합니다.",
                       "fix": "날씨 예보·행사 계획처럼 미래 값을 아는 변수 위주로 쓰고, 미래 구간은 참고용으로 보세요"})
    elif algo_id in ("sarimax", "lgbm_demand"):
        tries.append("날씨·휴일·가격 같은 영향 변수를 골라 다시 실행하고 검증 WAPE 비교")
    eff = ex.get("effects") or []
    if eff:
        sig = sorted([e for e in eff if e.get("p_value") is not None and e["p_value"] < 0.05], key=lambda e: -abs(e.get("pct") or e["coef"]))
        if sig:
            desc = [f"`{e['term']}` " + (f"{e['pct']:+.1%}" if e.get("pct") is not None else f"{e['coef']:+.4g}") for e in sig[:5]]
            unit = "1 늘 때(범주는 기준 범주 대비) 수요 변화율" if hp.get("log") else "1 늘 때(범주는 기준 범주 대비) 수요 변화량"
            points.append(f"유의한 영향 변수 효과 ({unit}): " + ", ".join(desc) + ".")
        weak = [e["term"] for e in eff if e.get("p_value") is not None and e["p_value"] >= 0.05]
        if weak:
            points.append(f"효과가 뚜렷하지 않은 영향 변수 (p ≥ 0.05): {', '.join(weak[:6])} → 빼고 실행해 WAPE·AIC를 비교해 볼 만합니다.")
    if algo_id == "lgbm_demand":
        fi = [f["feature"] for f in r.get("feature_importance") or []][:3]
        if fi:
            points.append(f"예측에 크게 기여한 피처: {', '.join(fi)}.")
        points.append("예측 구간은 모형 이론이 아니라 과거 예측 오차에서 정한 경험적 95% 폭입니다.")
    sk = m.get("skill")
    naive = "한 주기 전 같은 시점 값" if period > 1 else "마지막 값"
    if sk is not None:
        if sk > 0.1:
            points.append(f"'{naive}을 그대로 쓰는' 단순 예측보다 오차가 {sk:.0%} 작습니다 → 모형이 추세·패턴을 실제로 배웠습니다.")
        elif sk > -0.05:
            points.append(f"단순 예측({naive})과 오차가 거의 같습니다 ({sk:+.0%}) → 이 데이터에서는 모형의 이점이 크지 않습니다.")
        else:
            issues.append({"issue": f"단순 예측({naive})보다 오차가 {-sk:.0%} 큽니다 → 모형이 패턴을 잘못 잡았거나 검증 구간에 구조 변화가 있습니다.",
                           "fix": "계절 주기·차분·로그 변환 설정을 바꾸거나, 다른 시계열 모델과 비교하세요"})
    cov, sc = m.get("interval_coverage"), fc.get("interval_scale") or {}
    if algo_id in ("prophet", "patchtst") and sc and max(sc.get("test", 1), sc.get("future", 1)) > 1.01:
        points.append(f"{'Prophet 자체' if algo_id == 'prophet' else '학습 창의 오차로 만든'} 예측 구간은 좁게 나오기 쉬워, 실제 오차에 맞게 넓혔습니다: 검증 구간 ×{sc.get('test', 1):.2f} "
                      f"(학습 구간 안 예비 검증 기준), 미래 예측 ×{sc.get('future', 1):.2f} (검증 구간 기준).")
    if cov is not None and n_test >= 10:
        inside = round(cov * n_test)
        if cov < 0.8:
            issues.append({"issue": f"검증 구간에서 실제 값이 95% 예측 구간 안에 든 비율이 {cov:.0%} ({inside}/{n_test}시점)뿐입니다 → 구간이 실제 불확실성보다 좁습니다.",
                           "fix": "미래 예측 구간도 이만큼 낙관적일 수 있으니 넓게 해석하거나, 로그 변환·계절 방식을 바꿔 오차를 줄여 보세요"})
        else:
            points.append(f"검증 구간에서 실제 값이 95% 예측 구간 안에 든 비율 {cov:.0%} ({inside}/{n_test}시점)"
                          + (" → 구간 폭이 실제 오차와 잘 맞습니다." if cov < 1 else " → 구간이 다소 넉넉할 수 있습니다."))
    lb = m.get("ljung_box_p")
    if lb is not None:
        if lb < 0.05:
            issues.append({"issue": f"잔차에 자기상관이 남아 있습니다 (Ljung-Box p = {lb:.3g}) → 모형이 잡지 못한 패턴이 있습니다.",
                           "fix": "계절 주기를 확인하고, 영향 변수를 더하거나 트리 개수·잎 개수를 바꿔 보세요" if algo_id == "lgbm_demand"
                           else "차수를 늘리거나(ARIMA 자동 탐색) 계절 주기를 확인하세요"})
        else:
            points.append(f"잔차에 남은 자기상관이 없습니다 (Ljung-Box p = {lb:.3g}) → 남은 오차는 예측할 수 없는 잡음에 가깝습니다.")
    coefs = {c["term"]: c["coef"] for c in r.get("coefficients") or []}
    if algo_id == "holt_winters" and coefs:
        a = coefs.get("alpha", 0)
        desc = [f"α(수준) {a:.3f} — " + ("최근 값에 크게 반응" if a > 0.5 else "긴 기간을 고르게 평균")]
        if "beta" in coefs:
            desc.append(f"β(추세) {coefs['beta']:.3f}" + (" — 추세가 거의 고정" if coefs["beta"] < 0.05 else " — 추세가 최근 변화를 바로 따라감" if coefs["beta"] > 0.5 else ""))
        if "gamma" in coefs:
            desc.append(f"γ(계절) {coefs['gamma']:.3f}" + (" — 계절 모양이 빠르게 바뀜" if coefs["gamma"] > 0.5 else " — 계절 모양이 안정적"))
        points.append("평활 계수: " + ", ".join(desc) + ".")
    elif algo_id == "prophet" and coefs:
        k, used = coefs.get("trend_slope"), int(coefs.get("changepoints_used") or 0)
        if k is not None:
            points.append(f"추세: 마지막 기울기 시점당 {k:+.4g}{' (로그 단위)' if hp.get('log') else ''} · 실제로 꺾인 변화점 {used}개"
                          + (" → 추세가 여러 번 바뀌었습니다. 마지막 기울기가 그대로 이어진다고 보고 예측하므로 먼 미래는 조심하세요." if used >= 5
                             else " → 추세가 거의 한 방향으로 이어졌습니다." if used == 0 else "."))
        tries.append("추세 유연성(changepoint_prior_scale)을 0.01·0.5로 바꿔 검증 RMSE 비교")
    elif algo_id == "arima":
        weak = [c["term"] for c in r.get("coefficients") or [] if c.get("p_value") is not None and c["p_value"] > 0.05]
        if weak:
            points.append(f"유의하지 않은 계수 (p > 0.05): {', '.join(weak)} → 이 항을 빼고(차수를 줄여) AIC를 비교해 볼 만합니다.")
    fut = fc.get("future") or []
    if fut:
        xs = fc.get("x_future") or []
        lo, hi = fc["future_lo"][-1], fc["future_hi"][-1]
        band = f"95% 구간 {lo:.4g} ~ {hi:.4g}" if fc.get("log") else f"95% 구간 ±{(hi - lo) / 2:.3g}"
        points.append(f"전체 데이터로 다시 학습해 {len(fut)}시점 앞까지 예측: 마지막 예측{f'({xs[-1]})' if xs else ''} {fut[-1]:.4g} "
                      f"({band})." + (" 먼 미래일수록 구간이 넓어집니다." if fc.get("interval") != "empirical" else ""))
    if not hp.get("log") and (m.get("mape") is not None):
        tries.append("로그 변환을 켜고 검증 RMSE 비교 (변동 폭이 값에 비례해 커질 때 유리)")
    tries.append("검증 비율을 바꿔(예: 마지막 10%·30%) 오차가 비슷한지 확인")
    return points, issues, tries


def _survival_points(algo_id: str, r: dict, hp: dict):
    """생존분석: 사건·중도절단 수, 그룹별 중앙 생존시간과 로그순위 검정(KM), 위험비와 일치도(Cox)."""
    m, sv = r["metrics"], r.get("survival") or {}
    points, issues, tries = [], [], []
    n, ev = int(m["n"]), int(m["n_events"])
    unit = sv.get("time_label", "시간")
    cl = f"{float(hp.get('conf_level', 0.95)):.0%}"  # 신뢰수준 표기
    points.append(f"분석 {n:,}행 중 사건 {ev:,}건, 중도절단(관찰 끝까지 사건 없음) {n - ev:,}건({(n - ev) / n:.0%}).")
    if (n - ev) / n > 0.8:
        issues.append({"issue": f"중도절단이 {(n - ev) / n:.0%}로 많아 곡선 뒷부분과 계수가 불안정할 수 있습니다",
                       "fix": "관찰 기간이 더 긴 데이터를 쓰거나, 사건이 충분한 앞 구간 위주로 해석하세요"})

    def med(g):
        if g.get("median") is None:
            return "중앙값 도달 안 함 (끝까지 절반 이상 생존)"
        ci = f" ({cl} 구간 {g['median_lo']:.4g} ~ {g['median_hi']:.4g})" if g.get("median_lo") is not None and g.get("median_hi") is not None else \
            f" (구간 하한 {g['median_lo']:.4g}, 상한은 추정 안 됨)" if g.get("median_lo") is not None else ""
        return f"중앙 생존시간 {g['median']:.4g}{ci}"

    groups = sv.get("groups") or []
    if algo_id == "kaplan_meier":
        for g in groups:
            points.append(f"{g['name']}: {g['n']:,}행 · 사건 {g['events']:,}건 — {med(g)}.")
        lr = sv.get("logrank")
        if lr:
            sig = lr["p_value"] < 0.05
            points.append(f"로그순위 검정: 카이제곱 {lr['chi2']:.3f} (자유도 {lr['df']}), p = {lr['p_value']:.3g} → "
                          + ("그룹 간 생존곡선이 **유의하게 다릅니다**." if sig else "그룹 간 차이가 통계적으로 뚜렷하지 않습니다."))
            if sig:
                tries.append("Cox 비례위험 회귀로 다른 변수를 보정해도 이 그룹 차이가 남는지 확인")
        else:
            tries.append("그룹 열을 골라 그룹별 생존곡선과 로그순위 검정 보기")
        small = [g["name"] for g in groups if g["events"] < 5]
        if small:
            issues.append({"issue": f"사건이 5건 미만인 그룹이 있습니다 ({', '.join(small)}) — 이 그룹의 곡선과 중앙값은 믿기 어렵습니다",
                           "fix": "작은 그룹을 비슷한 그룹과 합치세요"})
    else:
        coefs = r.get("coefficients") or []
        sig = [c for c in coefs if c["p_value"] is not None and c["p_value"] < 0.05]
        for c in sorted(sig, key=lambda c: c["p_value"])[:5]:
            hr = c["hazard_ratio"]
            if hr is None or c.get("hr_low") is None or c.get("hr_high") is None:  # 분리 등으로 exp가 넘친 항
                points.append(f"`{c['term']}`: 계수 {c['coef']:.3g} (p = {c['p_value']:.2g}) — 위험비가 너무 커서 계산되지 않았습니다.")
                continue
            points.append(f"`{c['term']}`: 위험비 {hr:.3g} ({cl} 구간 {c['hr_low']:.3g} ~ {c['hr_high']:.3g}, p = {c['p_value']:.2g}) — "
                          + (f"1 늘(해당하)면 사건 위험이 {hr - 1:.0%} 높아집니다." if hr >= 1 else f"1 늘(해당하)면 사건 위험이 {1 - hr:.0%} 낮아집니다."))
        ns = [c["term"] for c in coefs if c not in sig]
        if ns:
            points.append(f"유의하지 않은 항 (p ≥ 0.05): {', '.join(ns[:8])}{' 외' if len(ns) > 8 else ''}.")
        cidx = m.get("concordance")
        if cidx is None:
            cidx = 0.5
            issues.append({"issue": "비교할 수 있는 쌍(먼저 사건이 난 행과 그 뒤까지 관찰된 행)이 없어 일치도를 계산하지 못했습니다",
                           "fix": "사건 시점이 다양한 데이터인지 확인하세요"})
        points.append(f"일치도(C-index) {cidx:.3f} — 사건 순서를 위험 점수로 맞히는 비율 (0.5 = 무작위, 0.7 이상이면 쓸 만함). "
                      f"우도비 검정 p = {m['lr_p_value']:.3g}.")
        if m.get("concordance") is not None and cidx < 0.6:
            issues.append({"issue": f"일치도가 {cidx:.3f}로 낮아 위험 순위를 거의 구분하지 못합니다",
                           "fix": "사건과 관련 있을 만한 변수를 더 넣거나, 카플란-마이어로 변수별 차이부터 확인하세요"})
        if any(abs(c["coef"]) > 5 for c in coefs):
            issues.append({"issue": "계수 절댓값이 5를 넘는 항이 있습니다 — 한 범주에 사건이 전혀 없거나(분리) 단위가 매우 작은 변수일 수 있습니다",
                           "fix": "해당 범주를 합치거나 변수 단위를 바꾸세요 (예: 원 → 만 원)"})
        if len(groups) == 3:
            points.append("위험 점수를 1/3씩 나눈 세 그룹의 생존곡선이 잘 벌어질수록 모형의 구분력이 좋습니다: "
                          + ", ".join(f"{g['name']} {med(g).replace('중앙 생존시간 ', '중앙값 ')}" for g in groups) + ".")
        tries.append("R 코드의 cox.zph 결과로 비례위험 가정(효과가 시간에 따라 일정한지) 확인")
    if m.get("median_survival") is not None and algo_id == "kaplan_meier" and len(groups) > 1:
        points.append(f"전체 중앙 생존시간: {m['median_survival']:.4g} ({unit} 단위).")
    return points, issues, tries


def _cv_points(task: str, r: dict):
    """교차검증: 평균 ± 표준편차로 성능의 흔들림을 보고, 한 번의 테스트 점수가 운이었는지 판단."""
    cv = r.get("cv")
    if not cv:
        return [], [], []
    key = next((k for k in MAIN_METRIC.get(task, ()) if cv["mean"].get(k) is not None), None)
    if key is None:
        return [], [], []
    label = METRIC_NAME[key]
    mean, sd = cv["mean"][key], cv["std"].get(key) or 0.0
    vals = [s[key] for s in cv["scores"] if s.get(key) is not None]
    points = [f"{cv['folds']}겹 교차검증 {label}: 평균 {mean:.3f} ± {sd:.3f} (조각별 {min(vals):.3f} ~ {max(vals):.3f})"]
    issues = []
    test = r["metrics"].get(key)
    if test is not None and sd > 0:
        z = (test - mean) / sd
        if abs(z) <= 1.5:
            points.append(f"테스트 {label} {test:.3f}는 교차검증 범위 안에 있어, 분할 운에 크게 좌우되지 않은 점수입니다.")
        else:
            side = "높게" if z > 0 else "낮게"
            issues.append({"issue": f"테스트 {label} {test:.3f}가 교차검증 평균보다 눈에 띄게 {side} 나왔습니다 → 이번 분할이 운이 "
                                    f"{'좋았을' if z > 0 else '나빴을'} 수 있습니다.",
                           "fix": f"성능은 교차검증 평균({mean:.3f})으로 보고하세요"})
    spread = max(vals) - min(vals)
    if spread > 0.1 or (abs(mean) > 1e-9 and sd / abs(mean) > 0.1):
        issues.append({"issue": f"교차검증 조각 사이 {label} 차이가 {spread:.3f}로 큽니다 → 데이터가 적거나 모델이 데이터 구성에 민감합니다.",
                       "fix": "모델을 단순하게(깊이 제한·규제 강화) 하거나 데이터를 늘리세요"})
    return points, issues, []


TUNE_SCORE_LABEL = {"roc_auc": "ROC-AUC", "accuracy": "정확도", "r2": "R²", "average_precision": "PR-AUC", "f1": "F1",
                    "f1_macro": "F1(macro)", "balanced_accuracy": "균형 정확도", "neg_root_mean_squared_error": "−RMSE",
                    "neg_mean_absolute_error": "−MAE"}
TUNE_METHOD_LABEL = {"random": "무작위 탐색", "grid": "격자 탐색", "halving": "연속 절반 버리기", "sobol": "준난수(Sobol) 탐색",
                     "tpe": "베이지안 최적화(TPE)", "gp": "베이지안 최적화(가우시안 프로세스)", "cmaes": "진화 전략(CMA-ES)"}


def _tuning_points(t: dict, algo: dict):
    label = TUNE_SCORE_LABEL.get(t["scoring"], t["scoring"])
    method = t.get("method", "random")
    best_t = next(x for x in t["trials"] if x["params"] == t["best_params"])
    cur_t = next(x for x in t["trials"] if x.get("current"))
    cur = t.get("current")
    gain = t["best"] - cur if cur is not None else float("inf")
    if cur is not None:
        cur_txt = f"현재 설정 {cur:.4f} → 최적 {t['best']:.4f} ({gain:+.4f})"
    elif method == "halving" and cur_t.get("state") == "complete":
        cur_txt = f"현재 설정은 적은 행 단계에서 탈락 → 최적 {t['best']:.4f}"
    elif cur_t.get("state") == "pruned":
        cur_txt = f"현재 설정은 앞쪽 폴드 점수가 낮아 조기 중단 → 최적 {t['best']:.4f}"
    else:
        cur_txt = f"현재 설정은 교차검증에서 학습에 실패 → 최적 {t['best']:.4f}"
    how = TUNE_METHOD_LABEL.get(method, method) + (" + 조기 중단" if t.get("prune") else "")
    points = [f"자동 탐색({how}): 후보 {t['n_candidates']}개 조합을 학습 데이터 {t['folds']}겹 교차검증 {label}로 비교했습니다 "
              f"(테스트 데이터는 탐색에 쓰지 않음). {cur_txt}."]
    if t["scoring"].startswith("neg_"):
        points.append(f"{label}는 오차에 마이너스를 붙인 값이라 0에 가까울수록(클수록) 좋습니다.")
    if t.get("n_failed"):
        points.append(f"학습에 실패한 조합 {t['n_failed']}개는 순위에서 제외했습니다 (데이터에 비해 설정이 맞지 않는 경우).")
    if t.get("n_pruned"):
        points.append(f"앞쪽 폴드 점수가 낮은 조합 {t['n_pruned']}개는 끝까지 학습하지 않고 중단해 시간을 아꼈습니다 (순위에서 제외).")
    if method == "halving":
        stages = sorted({h["n_rows"] for h in t.get("history", []) if h.get("n_rows")})
        if len(stages) > 1:
            points.append(f"연속 절반 버리기: 행 수를 {' → '.join(map(str, stages))}로 늘려 가며 상위 후보만 남겼습니다. "
                          "적은 행에서 늦게 좋아지는 조합은 일찍 떨어질 수 있습니다.")
    if t.get("importance"):
        top = sorted(t["importance"].items(), key=lambda kv: -kv[1])
        points.append("점수 차이를 가장 많이 설명한 하이퍼파라미터: " + ", ".join(f"`{k}` {v:.0%}" for k, v in top[:3])
                      + " — 다음 탐색은 이 값들에 집중하면 효율적입니다.")
    tries = []
    changed = [f"`{k}` {cur_t['params'][k]} → {v}" for k, v in t["best_params"].items() if cur_t["params"].get(k) != v]
    if not changed:
        points.append("현재 설정이 후보 중 가장 좋았습니다. 하이퍼파라미터보다 피처·데이터를 바꿔 보는 편이 효과적일 수 있습니다.")
    else:
        points.append("바뀐 값: " + ", ".join(changed[:8]))
        if cur is not None and gain < (best_t.get("std") or 0):
            points.append(f"개선 폭({gain:.4f})이 교차검증 표준편차({best_t['std']:.4f})보다 작아, 기존 설정과 **사실상 비슷한 성능**입니다.")
    bounds = {h["key"]: (h.get("min"), h.get("max")) for h in algo["hyperparameters"]}
    # 후보의 끝값이면서 허용 범위 끝(예: 잎 최소 1, 비율 1.0)이나 특수값 0(제한 없음·자동)이 아닌 경우만: 바깥에 더 나은 값이 있을 수 있다
    def _at_end(k, v):
        sp = (t.get("space") or {}).get(k)
        if sp and sp.get("kind") in ("int", "float"):  # 범위 탐색: 범위 끝 2% 안
            lo, hi = sp["low"], sp["high"]
            if sp.get("log") and lo > 0 and v > 0:
                lo, hi, v = math.log(lo), math.log(hi), math.log(v)
            return hi > lo and min(abs(v - lo), abs(v - hi)) <= 0.02 * (hi - lo)
        return len(t["search"][k]) > 2 and v in (t["search"][k][0], t["search"][k][-1])

    edge = [k for k, v in t["best_params"].items() if k in t["search"]
            and isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0
            and _at_end(k, v) and v not in bounds.get(k, ())]
    if edge:
        tries.append("최적값이 탐색 후보의 끝값입니다 (" + ", ".join(f"`{k}`={t['best_params'][k]}" for k in edge[:4])
                     + ") — 그 바깥 값을 직접 넣어 한 번 더 확인")
    if t["n_candidates"] <= 11 and method != "grid" and t["n_candidates"] >= t.get("n_requested", 0):  # 같은 조합만 반복해 뽑혔으면(공간이 작음) 늘려도 소용없음
        tries.append("자동 탐색 조합을 20~40개로 늘려 더 넓게 탐색")
    if method in ("random", "grid", "halving") and t["n_candidates"] >= 10:
        tries.append("탐색 방식을 베이지안 최적화(TPE)로 바꿔, 후보 목록 사이 값까지 범위로 탐색")
    return points, [], tries


# ---------------------------------------------------------------- 한눈에 보기 (결론 한 줄 + 핵심 지표)
def _recommend_points(algo_id: str, r: dict, hp: dict):
    """추천: 지표는 '숨긴 새 구매를 상위 K개 안에 맞혔나'. 상품 이름·사용자 ID는 넣지 않음 (숫자만)."""
    m, rc, base = r["metrics"], r.get("recommend") or {}, r.get("baseline") or {}
    k = int(rc.get("k", hp.get("k", 10)))
    points, issues, tries = [], [], []
    n_eval = int(m.get("n_eval_users", 0))
    points.append(f"사용자 {int(m['n_users']):,}명 × 상품 {int(m['n_items']):,}개 (표의 {_pct(m['density'])}만 채워짐) — "
                  f"{rc.get('split', '')}. 검증한 사용자 {n_eval:,}명.")
    prec, rec, ndcg, hr = m["precision_at_k"], m["recall_at_k"], m["ndcg_at_k"], m["hit_rate"]
    points.append(f"상위 {k}개 추천 중 평균 {prec * k:.2f}개가 실제로 산 새 상품입니다 (정밀도 {_pct(prec)}, 재현율 {_pct(rec)}). "
                  f"사용자 {_pct(hr)}는 추천 {k}개 중 하나 이상을 실제로 샀습니다.")
    vs = m.get("ndcg_vs_popularity")
    if algo_id == "popularity":
        points.append(f"NDCG@{k} {ndcg:.3f}: 모두에게 같은 인기 상품을 추천한 기준 점수입니다. 다른 추천 모델이 이 점수를 넘는지 보세요.")
    elif vs is not None and base:
        points.append(f"NDCG@{k} {ndcg:.3f} — 인기 기반 추천({base['ndcg_at_k']:.3f})보다 "
                      + (f"{vs:.0%} 높습니다." if vs > 0.05 else f"{-vs:.0%} 낮습니다." if vs < -0.05 else "비슷합니다."))
        if vs <= 0.05:
            issues.append({"issue": f"인기 상품만 추천해도 이 모델과 {'비슷한' if vs > -0.05 else '더 좋은'} 성능입니다 → 개인화의 이득이 아직 없습니다.",
                           "fix": {"item_cf": "이웃 상품 수를 바꾸거나 행렬 분해(ALS)와 비교하세요",
                                   "als": "숨은 취향 축을 줄이거나(16) 규제를 키워(1) 보세요",
                                   "assoc_rules": "장바구니에 상품이 여러 개 담기는 데이터인지 확인하고, 최소 지지도를 낮추거나 EASE·아이템 협업 필터링과 비교하세요",
                                   "content_based": "상품 이름이 내용을 잘 나타내는지 확인하고, 협업 필터링과 비교하세요",
                                   "user_cf": "이웃 사용자 수를 바꾸거나 EASE·RP3β와 비교하세요",
                                   "ease": "규제 λ를 바꿔(10·500) 보세요",
                                   "rp3beta": "β(인기 낮추기)를 0·1로 바꿔 보세요",
                                   "bpr": "학습 반복을 늘리거나 자동 탐색으로 학습률·규제를 고르세요",
                                   "lightgcn": "학습 반복을 늘리거나 임베딩 크기를 줄여 보세요",
                                   "markov": "사용자마다 장바구니가 여러 번 있는지 확인하고, 순서를 쓰지 않는 EASE와 비교하세요",
                                   "sasrec": "사용자가 수천 명 이상일 때 강한 모델입니다. 학습 반복을 늘리거나 마르코프 전이와 비교하세요",
                                   "hybrid": "이름(글) 비중을 0.1·0.6으로 바꿔 보세요"}.get(algo_id, "다른 추천 모델과 비교하세요")})
    cov, bcov = m["coverage"], base.get("coverage")
    points.append(f"커버리지 {_pct(cov)}: 전체 상품 중 한 번이라도 추천된 상품의 비율입니다"
                  + (f" (인기 기반 {_pct(bcov)})." if bcov is not None else " — 모두에게 같은 목록이라 매우 낮습니다." if algo_id == "popularity" else "."))
    if algo_id != "popularity" and cov < 0.05:
        issues.append({"issue": f"추천이 상품 {_pct(cov)}에만 몰려 있습니다 → 인기 상품 위주로 추천하고 있습니다.",
                       "fix": "아이템 협업 필터링·ALS처럼 개인화가 강한 모델과 비교하세요"})
    if rc.get("top20_share") is not None:
        points.append(f"상위 20% 상품이 전체 구매 기록(사용자·상품 쌍)의 {_pct(rc['top20_share'])}를 차지합니다 (롱테일 — 이 비율이 클수록 인기 기반이 강함).")
    if rc.get("cold_items"):
        points.append(f"검증 기간에 처음 나온 상품 {rc['cold_items']:,}개는 학습 기록이 없어 어떤 모델도 추천할 수 없습니다.")
    if algo_id == "assoc_rules":
        nr, ru = int(rc.get("n_rules", 0)), int(rc.get("rule_users", 0))
        top = (rc.get("rules") or [{}])[0]
        points.append(f"장바구니 {int(rc.get('n_baskets', 0)):,}개" + ("" if rc.get("time_col") else "(시간 열이 없어 사용자 한 명의 전체 구매를 장바구니 하나로 봄)")
                      + f"에서 규칙 {nr:,}개를 찾았습니다"
                      + (f" — 가장 강한 규칙은 평소보다 {top['lift']:.1f}배 자주 함께 담깁니다 (향상도)." if top.get("lift") else "."))
        sup, size = rc.get("support_used"), rc.get("basket_size")
        if sup is not None and sup < hp.get("min_support", 0.01) * 0.999:
            points.append(f"최소 지지도 {hp.get('min_support', 0.01):g}로는 규칙이 하나도 없어 {sup:.3g}까지 자동으로 낮췄습니다 "
                          "(드문 규칙은 우연일 수 있으니 함께 담긴 횟수도 확인하세요).")
        if size is not None and size < 1.5 and nr > 0:
            issues.append({"issue": f"장바구니당 상품이 평균 {size:.2f}개뿐입니다 → 한 번에 하나씩 기록되는 데이터(평점·시청 기록)라 '함께 담기' 규칙이 드물고, "
                                    "규칙으로 고른 추천이 인기 순보다 약하기 쉽습니다. 규칙 표는 '함께 소비되는 상품' 분석용으로 보세요.",
                           "fix": "추천 정확도가 목적이면 EASE·마르코프 전이(다음 구매)·아이템 협업 필터링을 쓰세요"})
        if nr == 0:
            issues.append({"issue": ("지지도를 최저(두 장바구니에서 함께 나온 쌍)까지 낮춰도 신뢰도 기준을 넘는 규칙이 없습니다"
                                     if sup is not None and sup < hp.get("min_support", 0.01) * 0.999 else "지지도·신뢰도 기준을 넘는 규칙이 없습니다")
                                    + (f" — 장바구니당 상품이 평균 {size:.2f}개뿐이라 함께 담긴 쌍이 거의 없습니다." if size is not None and size < 1.5 else ".")
                                    + " 추천은 모두 인기 순입니다.",
                           "fix": "한 번에 하나씩 담기는 데이터(평점·시청 기록)는 순서 기반(마르코프 전이)·아이템 협업 필터링·EASE를 쓰세요"})
        elif n_eval and ru / n_eval < 0.5:
            issues.append({"issue": f"검증 사용자 {n_eval:,}명 중 {ru:,}명만 규칙으로 추천받았습니다 → 나머지는 인기 순 추천입니다.",
                           "fix": f"최소 지지도를 {(sup if sup is not None else hp.get('min_support', 0.01)) / 2:.3g}처럼 낮추거나 최소 신뢰도를 낮추세요"})
    if n_eval < 50:
        issues.append({"issue": f"검증한 사용자가 {n_eval}명뿐이라 지표가 우연에 크게 흔들립니다.",
                       "fix": "기간을 늘리거나 사용자가 더 많은 데이터를 쓰세요"})
    if algo_id != "als" and m["density"] < 0.002:
        tries.append("표가 매우 희소합니다 — 행렬 분해(ALS)와 비교")
    if algo_id == "popularity":
        tries.append("아이템 협업 필터링을 실행해 인기 기반보다 나은지 보기")
    return points, issues, tries


def _rating_points(algo_id: str, r: dict, hp: dict):
    """평점 예측: 숨긴 평점을 얼마나 가깝게 맞혔나 (RMSE). 상품 이름·사용자 ID는 넣지 않음."""
    m, rt, base, tm = r["metrics"], r.get("rating") or {}, r.get("baseline") or {}, r.get("train_metrics") or {}
    points, issues, tries = [], [], []
    lo, hi = (rt.get("scale") or [0, 0])
    points.append(f"사용자 {int(m['n_users']):,}명 × 상품 {int(m['n_items']):,}개 (표의 {_pct(m['density'])}만 채워짐) — "
                  f"평점 {int(m['n_test_ratings']):,}건을 무작위로 숨기고 맞혔습니다. 평점 범위 {lo:g} ~ {hi:g}, 평균 {rt.get('mean', 0):.2f}.")
    rmse, mae, sk = m["rmse"], m["mae"], m.get("skill")
    points.append(f"RMSE {rmse:.3f} · MAE {mae:.3f}: 예측 평점이 실제와 평균 {mae:.2f}점 정도 어긋납니다"
                  + (f" (모두에게 평균 {rt.get('mean', 0):.2f}점을 예측한 기준선 RMSE {base['rmse']:.3f})." if base.get("rmse") else "."))
    if sk is not None:
        if sk > 0.02:
            points.append(f"기준선보다 RMSE를 {sk:.0%} 줄였습니다.")
        else:
            issues.append({"issue": f"전체 평균으로 예측한 기준선과 거의 같습니다 (개선 {sk:.0%}) → 사용자·상품 차이를 거의 못 잡았습니다.",
                           "fix": "규제를 줄이거나, 사용자·상품마다 평점이 더 많은 데이터를 쓰세요"})
    if tm.get("rmse") and rmse > 0 and tm["rmse"] < 0.7 * rmse:
        issues.append({"issue": f"학습 RMSE {tm['rmse']:.3f}가 검증 RMSE {rmse:.3f}보다 훨씬 낮습니다 → 학습 평점에 과하게 맞춰졌습니다(과적합).",
                       "fix": ("취향 축 규제를 키우거나(20·40) 숨은 취향 축을 줄이세요" if algo_id == "svd_rating" else "규제를 키우세요")})
    if rt.get("user_bias_sd") is not None:
        points.append(f"사용자 편향의 표준편차 {rt['user_bias_sd']:.2f}점, 상품 편향의 표준편차 {rt['item_bias_sd']:.2f}점 — "
                      + ("사람마다 후하고 박한 차이가 상품 차이보다 큽니다." if rt["user_bias_sd"] > rt["item_bias_sd"] else "상품마다 좋고 나쁜 차이가 사람 차이보다 큽니다."))
    if rt.get("n_cold"):
        points.append(f"숨긴 평점 중 {rt['n_cold']:,}건은 학습에 없던 사용자·상품이라 평균(과 아는 쪽 편향)으로 예측했습니다.")
    if m["n_test_ratings"] < 200:
        issues.append({"issue": f"숨긴 평점이 {int(m['n_test_ratings'])}건뿐이라 RMSE가 우연에 흔들립니다.",
                       "fix": "시드를 바꿔 여러 번 실행해 보세요"})
    tries.append("평점 예측 — 행렬 분해(SVD)와 RMSE 비교" if algo_id == "bias_baseline" else "편향 모델과 RMSE를 비교해 '취향 축'이 더하는 몫 확인")
    return points, issues, tries


def _headline(spec, r: dict, issues: list) -> tuple[str, list[dict]]:
    name, m, task = spec.algo["name"], r.get("metrics", {}), spec.task
    badges: list[dict] = []

    def badge(label, value, tone="ok"):
        badges.append({"label": label, "value": value, "tone": tone})

    tone = lambda x, cuts: "good" if x >= cuts[0] else "ok" if x >= cuts[1] else "bad"  # noqa: E731
    if task == "clustering":
        sil = m.get("silhouette")
        head = f"{name}로 {m.get('n_clusters', 0)}개 군집을 찾았습니다" + (f" (실루엣 {sil:.3f}, {_sil_level(sil)})." if sil is not None else ".")
        badge("군집 수", str(m.get("n_clusters", 0)))
        if sil is not None:
            badge("실루엣", f"{sil:.3f}", tone(sil, (0.5, 0.25)))
        if "noise_ratio" in m:
            badge("잡음", _pct(m["noise_ratio"]), "bad" if m["noise_ratio"] > 0.3 else "ok")
        if "ari" in m:
            badge("정답 일치 ARI", f"{m['ari']:.3f}", tone(m["ari"], (0.8, 0.5)))
            head += f" 정답 열과의 일치도는 ARI {m['ari']:.3f}입니다."
    elif task == "reduction":
        tw, k = m.get("trustworthiness"), m.get("n_components", 2)
        if spec.algo["id"] == "pca":
            head = f"주성분 {k}개가 전체 분산의 {_pct(m['explained_variance'])}를 설명합니다 (PC1 {_pct(m['pc1_variance'])})."
            badge("설명 분산", _pct(m["explained_variance"]), tone(m["explained_variance"], (0.7, 0.5)))
            badge("누적 80% 주성분", f"{m['components_for_80']}개")
        elif spec.algo["id"] == "ica":
            head = f"독립성분 {k}개를 분리했습니다 (평균 |첨도| {m['mean_abs_kurtosis']:.2f}, 담은 분산 {_pct(m['explained_variance'])})."
            badge("담은 분산", _pct(m["explained_variance"]), tone(m["explained_variance"], (0.7, 0.5)))
            badge("평균 |첨도|", f"{m['mean_abs_kurtosis']:.2f}", tone(m["mean_abs_kurtosis"], (1, 0.3)))
        elif spec.algo["id"] == "nmf":
            head = f"데이터를 부품 {k}개의 합으로 나눴습니다 (복원한 변동 {_pct(max(m['explained_variance'], 0))}, 재구성 오차 비율 {m['relative_error']:.3f})."
            badge("재구성 오차 비율", f"{m['relative_error']:.3f}", "good" if m["relative_error"] <= 0.3 else "ok" if m["relative_error"] <= 0.6 else "bad")
            badge("희소성", _pct(m["sparsity"]))
        elif spec.algo["id"] == "factor_analysis":
            kmo = m["kmo"]
            head = f"공통 요인 {k}개가 분산의 {_pct(m['explained_variance'])}를 설명합니다 (KMO {kmo:.2f})."
            badge("설명 분산", _pct(m["explained_variance"]), tone(m["explained_variance"], (0.6, 0.4)))
            badge("KMO", f"{kmo:.3f}", tone(kmo, (0.7, 0.6)))
            if "fit_p_value" in m:
                badge("적합도 p", f"{m['fit_p_value']:.3g}", "good" if m["fit_p_value"] >= 0.05 else "ok")
            badge("RMSR", f"{m['rmsr']:.3f}", "good" if m["rmsr"] <= 0.05 else "ok" if m["rmsr"] <= 0.08 else "bad")
        else:
            head = f"t-SNE 2D 지도를 만들었습니다 (이웃 보존도 {tw:.3f})."
            badge("KL 발산", f"{m['kl_divergence']:.3f}")
        if tw is not None:
            badge("이웃 보존도", f"{tw:.3f}", tone(tw, (0.9, 0.8)))
        if "ref_silhouette" in m:
            badge("정답 분리도", f"{m['ref_silhouette']:.3f}", tone(m["ref_silhouette"], (0.5, 0.25)))
            head += f" 정답 열 그룹의 분리도(실루엣)는 {m['ref_silhouette']:.3f}입니다."
    elif task == "anomaly":
        head = f"{name}이(가) {m['n_anomalies']:,}행({_pct(m['anomaly_rate'])})을 이상치로 표시했습니다"
        badge("이상치", f"{m['n_anomalies']:,}행 ({_pct(m['anomaly_rate'])})")
        if "roc_auc" in m:
            head += f" — 실제 라벨 대비 ROC-AUC {m['roc_auc']:.3f}, 재현율 {_pct(m['recall'])}."
            badge("ROC-AUC", f"{m['roc_auc']:.3f}", tone(m["roc_auc"], (0.9, 0.8)))
            badge("정밀도", _pct(m["precision"]), tone(m["precision"], (0.6, 0.3)))
            badge("재현율", _pct(m["recall"]), tone(m["recall"], (0.7, 0.4)))
        else:
            head += "."
    elif task == "test":
        t = r["test"]
        verdict = "차이가 있다고 볼 수 있습니다" if t["reject"] else "차이가 있다고 말할 근거가 부족합니다"
        head = f"{name} 결과: 유의수준 {t['alpha']:.0%}에서 그룹 간 {verdict} (p = {m['p_value']:.3g})."
        badge("p-value", f"{m['p_value']:.3g}", "good" if t["reject"] else "ok")
        for k, lab, cuts in (("cohens_d", "Cohen's d", (0.8, 0.5)), ("eta_squared", "eta²", (0.14, 0.06)),
                             ("rank_biserial", "순위이연 상관", (0.5, 0.3))):
            if k in m:
                badge(lab, f"{m[k]:.3f}", tone(abs(m[k]), cuts))
    elif task == "forecast" and r.get("tsa"):
        k = int(m["n_anomalies"])
        head = (f"{name}로 `{spec.target}`의 {r.get('n_rows', 0):,}시점 중 {k:,}시점({_pct(m['anomaly_rate'])})이 평소 패턴(추세 + 계절)에서 크게 벗어났습니다"
                + (f" — 높게 튐 {int(m['n_up'])}, 낮게 튐 {int(m['n_down'])}." if k else "."))
        badge("이상 시점", f"{k:,}개 ({_pct(m['anomaly_rate'])})", "ok" if k else "good")
        badge("계절 세기", f"{m['seasonal_strength']:.2f}", tone(m["seasonal_strength"], (0.6, 0.3)))
        badge("추세 세기", f"{m['trend_strength']:.2f}")
    elif task == "forecast" and r.get("panel"):
        w, bt, sk = m.get("wape"), m.get("backtest_wape"), m.get("skill")
        head = (f"{name}로 시계열 {int(m.get('n_series', 0)):,}개의 `{spec.target}`을(를) 예측했습니다 — 검증 구간 WAPE {_pct(w)}"
                + (f", 백테스트 평균 {_pct(bt)}" if bt is not None else "")
                + ((", 단순 예측과 비슷한 수준." if abs(sk) < 0.05 else f", 단순 예측보다 RMSE {abs(sk):.0%} {'작음' if sk > 0 else '큼'}.") if sk is not None else "."))
        if w is not None:
            badge("검증 WAPE", _pct(w), "good" if w < 0.3 else "ok" if w < 0.6 else "bad")
        if bt is not None:
            badge("백테스트 WAPE", _pct(bt))
        if sk is not None:
            badge("단순 예측 대비", f"{sk:+.0%}", tone(sk, (0.2, 0.0)))
        badge("시계열", f"{int(m.get('n_series', 0)):,}개")
    elif task == "forecast":
        rmse, sk = m["rmse"], m.get("skill")
        head = f"{name}로 `{spec.target}`을(를) 예측했습니다 — 검증 구간 RMSE {rmse:.4g}" + (
            (", 단순 예측과 비슷한 수준." if abs(sk) < 0.05 else f", 단순 예측보다 오차 {abs(sk):.0%} {'작음' if sk > 0 else '큼'}.")
            if sk is not None else ".")
        badge("검증 RMSE", f"{rmse:.4g}")
        if m.get("wape") is not None:
            badge("WAPE", _pct(m["wape"]), "good" if m["wape"] < 0.1 else "ok" if m["wape"] < 0.25 else "bad")
        elif m.get("mape") is not None:
            badge("MAPE", _pct(m["mape"]), "good" if m["mape"] < 0.05 else "ok" if m["mape"] < 0.15 else "bad")
        if sk is not None:
            badge("단순 예측 대비", f"{sk:+.0%}", tone(sk, (0.2, 0.0)))
        if m.get("ljung_box_p") is not None:
            badge("잔차 자기상관 p", f"{m['ljung_box_p']:.3g}", "good" if m["ljung_box_p"] >= 0.05 else "bad")
    elif task == "survival":
        n, ev = int(m["n"]), int(m["n_events"])
        if spec.algo["id"] == "cox":
            sig = [c for c in r.get("coefficients") or [] if c["p_value"] is not None and c["p_value"] < 0.05]
            top = min(sig, key=lambda c: c["p_value"]) if sig else None
            head = (f"{name}로 `{spec.target}`까지의 위험 요인을 분석했습니다 — 유의한 항 {len(sig)}개"
                    + (f", 가장 뚜렷한 `{top['term']}` 위험비 {top['hazard_ratio']:.3g}." if top and top.get("hazard_ratio") is not None else "."))
            if m.get("concordance") is not None:
                badge("일치도 (C-index)", f"{m['concordance']:.3f}", tone(m["concordance"], (0.7, 0.6)))
            badge("우도비 검정 p", f"{m['lr_p_value']:.3g}", "good" if m["lr_p_value"] < 0.05 else "bad")
        else:
            lr = (r.get("survival") or {}).get("logrank")
            med = m.get("median_survival")
            head = (f"{name}: {n:,}행 중 사건 {ev:,}건" + (f", 전체 중앙 생존시간 {med:.4g}" if med is not None else ", 절반 이상이 끝까지 생존")
                    + (f" — 그룹 간 차이 {'유의함' if lr['p_value'] < 0.05 else '뚜렷하지 않음'} (로그순위 p = {lr['p_value']:.3g})." if lr else "."))
            if med is not None:
                badge("중앙 생존시간", f"{med:.4g}")
            if lr:
                badge("로그순위 p", f"{lr['p_value']:.3g}", "good" if lr["p_value"] < 0.05 else "ok")
        badge("사건 / 전체", f"{ev:,} / {n:,}")
    elif task == "recommend" and "rmse" in m:
        sk = m.get("skill")
        head = f"{name}: 숨긴 평점을 RMSE {m['rmse']:.3f}로 맞혔습니다" + ("." if sk is None else f" (전체 평균 예측보다 {sk:+.0%}).")
        badge("RMSE", f"{m['rmse']:.3f}")
        badge("MAE", f"{m['mae']:.3f}")
        if sk is not None:
            badge("평균 예측 대비", f"{sk:+.0%}", tone(sk, (0.1, 0.02)))
    elif task == "recommend":
        k = int((r.get("recommend") or {}).get("k", spec.hyperparams.get("k", 10)))
        vs = m.get("ndcg_vs_popularity")
        head = f"{name}: 사용자마다 상품 {k}개를 추천 — NDCG@{k} {m['ndcg_at_k']:.3f}" + (
            "." if vs is None else f", 인기 기반보다 {vs:+.0%}.")
        badge(f"NDCG@{k}", f"{m['ndcg_at_k']:.3f}")
        badge(f"정밀도@{k}", _pct(m["precision_at_k"]))
        badge("적중률", _pct(m["hit_rate"]), "good" if m["hit_rate"] >= 0.5 else "ok" if m["hit_rate"] >= 0.2 else "bad")
        if vs is not None:
            badge("인기 기반 대비", f"{vs:+.0%}", tone(vs, (0.1, 0.0)))
        badge("커버리지", _pct(m["coverage"]))
    elif spec.algo.get("template") == "select":
        key, lab = ("accuracy", "정확도") if task == "classification" else ("r2", "R²")
        k, p, a, s = int(m["n_selected"]), int(m["n_features"]), m[f"{key}_all"], m[key]
        head = f"{name}로 피처 {p}개 중 {k}개를 골랐습니다 — 기준 모델 {lab} {a:.3f} → {s:.3f}."
        badge("고른 피처", f"{k} / {p}")
        badge(f"{lab} (고른 피처)", f"{s:.3f}", "good" if s >= a - 0.01 else "ok" if s >= a - 0.03 else "bad")
        badge(f"{lab} (전체 피처)", f"{a:.3f}")
    elif task == "classification":
        acc, base = m["accuracy"], r.get("baseline", {}).get("accuracy")
        lift = f"기준선보다 {(acc - base) * 100:+.1f}%p" if base is not None else ""
        if "roc_auc" in m:
            head = (f"{name} 모델의 `{spec.target}` 구분 능력은 '{_level(m['roc_auc'], (0.9, 0.8, 0.7))}' 수준입니다 "
                    f"(ROC-AUC {m['roc_auc']:.3f}, 정확도 {_pct(acc)}{', ' + lift if lift else ''}).")
        else:
            head = f"{name} 모델의 `{spec.target}` 분류 정확도는 {_pct(acc)}입니다" + (f" ({lift})." if lift else ".")
        badge("정확도", _pct(acc), tone(acc - (base or 0), (0.1, 0.03)) if base is not None else "ok")
        if base is not None:
            badge("기준선 대비", f"{(acc - base) * 100:+.1f}%p", tone(acc - base, (0.1, 0.03)))
        if "roc_auc" in m:
            badge("ROC-AUC", f"{m['roc_auc']:.3f}", tone(m["roc_auc"], (0.8, 0.7)))
        if "f1_macro" in m:
            badge("F1(macro)", f"{m['f1_macro']:.3f}", tone(m["f1_macro"], (0.8, 0.6)))
    else:
        r2 = m["r2"]
        head = f"{name} 모델이 `{spec.target}` 변동의 {_pct(max(r2, 0))}를 설명합니다 (R² {r2:.3f}, '{_level(r2, (0.8, 0.6, 0.3))}' 수준)."
        badge("R²", f"{r2:.3f}", tone(r2, (0.6, 0.3)))
        if "rmse" in m:
            badge("RMSE", f"{m['rmse']:.4g}")
        if "mae" in m:
            badge("MAE", f"{m['mae']:.4g}")
    cv = r.get("cv")
    if cv:
        key = next((k for k in MAIN_METRIC.get(task, ()) if cv["mean"].get(k) is not None), None)
        if key:
            badge(f"CV {METRIC_NAME[key]}", f"{cv['mean'][key]:.3f} ± {cv['std'].get(key) or 0:.3f}")
    if issues:
        head += f" 다만 확인할 문제가 {len(issues)}가지 있습니다."
    return head, badges


# ---------------------------------------------------------------- 하이퍼파라미터 의미
def _fmt_val(v) -> str:
    if isinstance(v, bool):
        return "켬" if v else "끔"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _hyperparams(spec, tuning: dict | None) -> list[dict]:
    guide = (spec.algo.get("guide") or {}).get("params", {})
    tuned = set()
    if tuning:
        cur = next((x["params"] for x in tuning.get("trials", []) if x.get("current")), {})
        tuned = {k for k, v in tuning.get("best_params", {}).items() if cur.get(k) != v}
    out = []
    for h in spec.algo.get("hyperparameters", []):
        k = h["key"]
        if k not in spec.hyperparams:
            continue
        g, v = guide.get(k, {}), spec.hyperparams[k]
        if "options" in g:
            comment = g["options"].get(str(v), "")
        elif v == 0 and "zero" in g:
            comment = g["zero"]
        elif "zero" in g and h.get("default") == 0:  # 기본값 0 = 제한 없음·자동: 크기 비교 대신 '직접 지정'의 효과
            comment = g.get("nonzero", "직접 지정한 값입니다.").replace("{v}", _fmt_val(v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and "up" in g:
            d = h.get("default")
            if v == d:
                comment = "기본값입니다."
            elif isinstance(d, (int, float)) and v > d:
                comment = f"기본값({_fmt_val(d)})보다 큼 → {g['up']}"
            else:
                comment = f"기본값({_fmt_val(d)})보다 작음 → {g['down']}"
        else:
            comment = ""
        out.append({"key": k, "label": h.get("label", k), "value": _fmt_val(v), "meaning": g.get("meaning", h.get("help", "")),
                    "comment": comment, "tuned": k in tuned})
    return out


# ---------------------------------------------------------------- 왜 이 모델인가
def _why(spec, r: dict) -> dict:
    g = spec.algo.get("guide") or {}
    n = (r.get("n_train") or 0) + (r.get("n_test") or 0)
    ctx = []
    if spec.task in ("clustering", "anomaly", "reduction"):
        ctx.append(f"이번 데이터: {r.get('n_rows') or 0:,}행, 피처 {len(spec.features)}개 (원-핫 후 {r.get('n_encoded', '?')}열), "
                   f"{TASK_LABEL[spec.task]} — 타겟 없이 전체 행 사용")
    elif spec.task == "survival":
        m = r.get("metrics") or {}
        ctx.append(f"이번 데이터: {int(m.get('n', 0)):,}행 (사건 {int(m.get('n_events', 0)):,}건), "
                   + (f"그룹 열 `{spec.features[0]}`" if spec.algo["id"] == "kaplan_meier" and spec.features else
                      "전체 곡선" if spec.algo["id"] == "kaplan_meier" else f"설명 변수 {len(spec.features)}개")
                   + " — 데이터를 나누지 않고 전체 행 사용")
    elif spec.task == "forecast" and r.get("tsa"):
        ctx.append(f"이번 데이터: {r.get('n_rows', 0):,}시점, 계절 주기 {r['tsa'].get('period')} — 검증 구간 없이 전체를 분해")
    elif spec.task == "forecast" and r.get("panel"):
        pn = r["panel"]
        ctx.append(f"이번 데이터: 시계열 {pn.get('n_series', 0):,}개 × {r.get('n_train', 0) + r.get('n_test', 0):,}시점 "
                   f"(마지막 {r.get('n_test', 0):,}시점 검증, 백테스트 {pn.get('folds', 1)}회)"
                   + (f", 나누는 열 {' × '.join(f'`{k}`' for k in pn.get('keys') or [])}" if pn.get("keys") else ", 시계열 하나")
                   + (f", 계절 주기 {pn['period']}" if pn.get("period", 1) > 1 else ""))
    elif spec.task == "forecast":
        p = (r.get("forecast") or {}).get("period", 1)
        ctx.append(f"이번 데이터: {n:,}시점 (학습 {r.get('n_train', 0):,} / 검증 마지막 {r.get('n_test', 0):,})"
                   + (f", 계절 주기 {p}" if p > 1 else ", 계절성 없음"))
    elif spec.task == "recommend" and r.get("rating"):
        ctx.append(f"이번 데이터: 평점 {n:,}건 (학습 {r.get('n_train', 0):,} / 숨김 {r.get('n_test', 0):,}) — 평점 열 `{spec.features[0]}`")
    elif spec.task == "recommend":
        m, rc = r.get("metrics") or {}, r.get("recommend") or {}
        ctx.append(f"이번 데이터: 기록 {rc.get('n_interactions', 0):,}건, 사용자 {int(m.get('n_users', 0)):,}명 × 상품 {int(m.get('n_items', 0)):,}개 — "
                   + rc.get("split", ""))
    elif spec.task != "test":
        ctx.append(f"이번 데이터: {n:,}행, 피처 {len(spec.features)}개, {TASK_LABEL[spec.task]} 문제")
    return {"how": g.get("how", spec.algo.get("description", "")), "strengths": g.get("strengths", []),
            "good_when": g.get("good_when", []), "context": ctx}


def _impute_points(spec, result: dict) -> list[str]:
    """결측 대체 방식을 바꿨거나 결측 표시 열을 넣었을 때만 한 줄 (기본 중앙값은 말하지 않음)."""
    imp, flags = getattr(spec, "impute", "median"), getattr(spec, "flag_cols", [])
    if spec.algo.get("template") != "ml" or (imp == "median" and not flags):
        return []
    how = {"median": "중앙값", "knn": "KNN(표준화한 거리로 가까운 학습 행 5개의 평균)",
           "iterative": "반복 대체(다른 수치 열로 선형회귀 예측)"}[imp]
    out = f"결측 대체: 수치형 빈 칸을 {how}로 채웠습니다 (학습 데이터에서만 배움, 범주형은 최빈값)"
    if flags:
        out += " + 결측 표시 열"
        fi = [f["feature"] for f in (result.get("feature_importance") or [])[:5]]
        top = [f for f in fi if str(f).startswith("missingindicator_")]
        if top:
            out += f". 중요도 상위에 결측 표시 열({', '.join(f'`{t}`' for t in top)})이 있어 '비어 있었다는 사실' 자체가 예측에 쓰였습니다"
    return [out + "."]


def explain(spec, result: dict, tuning: dict | None = None) -> dict:
    a = spec.algo["id"]
    if a == "ttest":
        points, issues, tries = _ttest_points(result)
    elif a == "anova":
        points, issues, tries = _anova_points({**result, "value_name": spec.target}, spec.hyperparams)
    elif a == "mannwhitney":
        points, issues, tries = _mwu_points(result)
    elif a in ("ols", "logit"):
        points, issues, tries = _glm_points(a, result, spec.hyperparams)
    elif spec.task == "clustering":
        points, issues, tries = _cluster_points(a, result, spec.hyperparams)
    elif spec.task == "anomaly":
        points, issues, tries = _anomaly_points(a, result, spec.hyperparams)
    elif spec.task == "reduction":
        points, issues, tries = _reduction_points(a, result, spec.hyperparams)
    elif spec.algo.get("template") == "select":
        points, issues, tries = _select_points(a, spec.task, result, spec.hyperparams)
    elif spec.task == "forecast" and result.get("tsa"):
        points, issues, tries = _tsa_points(result, spec.hyperparams)
    elif spec.task == "forecast" and result.get("panel"):
        points, issues, tries = _panel_points(a, result, spec.hyperparams)
    elif spec.task == "forecast":
        points, issues, tries = _forecast_points(a, result, spec.hyperparams)
    elif spec.task == "survival":
        points, issues, tries = _survival_points(a, result, spec.hyperparams)
    elif spec.task == "recommend" and result.get("rating"):
        points, issues, tries = _rating_points(a, result, spec.hyperparams)
    elif spec.task == "recommend":
        points, issues, tries = _recommend_points(a, result, spec.hyperparams)
    else:
        points, issues, tries = _ml_points(a, spec.task, result, spec.hyperparams)
    cp, ci, _ = _cv_points(spec.task, result)
    cv_tries = []
    if not result.get("cv") and spec.task in ("classification", "regression") and spec.algo.get("template") != "select" and (result.get("n_train") or 0) + (result.get("n_test") or 0) < 2000:
        cv_tries = ["교차검증(5겹)을 켜고 다시 실행 — 데이터가 많지 않아 테스트 점수가 분할 운에 흔들릴 수 있습니다"]
    tp, _, tt = _tuning_points(tuning, spec.algo) if tuning else ([], [], [])
    tp = _impute_points(spec, result) + tp
    if spec.algo.get("template") == "ml" and not tuning:
        tries.insert(0, "[🎯 자동 탐색]으로 하이퍼파라미터 조합을 교차검증으로 찾아보기")
    detected = issues + ci
    g = spec.algo.get("guide") or {}
    all_tries = []
    for t in tt + cv_tries + tries + g.get("tries", []):
        # 같은 모델과의 비교 제안이 두 번 나오지 않게 (규칙 제안 "같은 설정으로 X와 비교" vs 모델 안내 "X와 비교")
        if t not in all_tries and not (t.startswith("같은 설정으로") and any(t.split()[2].removesuffix("와(과)") in x for x in g.get("tries", []))):
            all_tries.append(t)
    results = spec.warnings + tp + points + cp
    head, badges = _headline(spec, result, detected)
    return {
        "v": VERSION, "headline": head, "badges": badges, "results": results,
        "hyperparams": _hyperparams(spec, tuning), "why": _why(spec, result),
        "issues": detected, "limits": g.get("weaknesses", []), "tries": all_tries[:6],
        # 이전 형식 (대화 컨텍스트·예전 화면 호환)
        "points": results + [i["issue"] for i in detected],
        "suggestions": [i["fix"] for i in detected] + all_tries[:6],
    }


def explain_error(error: str) -> dict:
    hints = []
    if "singular" in error.lower() or "perfect separation" in error.lower():
        hints.append("완전 분리 또는 다중공선성 문제입니다. 타겟을 거의 완벽히 예측하는 피처나 중복 피처를 빼 보세요.")
    if "memory" in error.lower():
        hints.append("메모리가 부족합니다. 피처 수나 트리 개수를 줄여 보세요.")
    if "제한 시간" in error:
        hints.append("트리 개수·부스팅 라운드를 줄이거나 데이터를 샘플링해 보세요.")
    return {"points": [f"실행 중 오류가 발생했습니다: {error}"], "suggestions": hints or ["로그 탭에서 전체 오류 메시지를 확인하세요."]}
