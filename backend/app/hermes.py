"""헤르메스 해설 (MVP: 규칙 기반).

모든 수치는 실행 엔진이 계산한 결과 JSON에서만 가져온다 (기획서 9.4).
LLM 해설·대화는 Phase 2에서 이 모듈 뒤에 붙인다.
"""

from .codegen import TASK_LABEL


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def dataset_insights(prof: dict, target: str | None = None, task: str | None = None) -> dict:
    n, cols = prof["n_rows"], prof["columns"]
    points = [f"{n:,}행 × {prof['n_cols']}열 데이터입니다."]
    missing = sorted((c for c in cols if c["missing"]), key=lambda c: -c["missing"])
    if missing:
        desc = ", ".join(f"`{c['name']}` {_pct(c['missing'] / n)}" for c in missing[:5])
        points.append(f"결측치가 있는 열이 {len(missing)}개 있습니다: {desc}. 머신러닝 모델은 자동으로 대체하고, 통계 모델은 해당 행을 제외합니다.")
    else:
        points.append("결측치가 없습니다.")
    ids = [c["name"] for c in cols if c["id_like"]]
    if ids:
        points.append(f"ID처럼 보이는 열은 피처에서 기본 제외했습니다: {', '.join(f'`{i}`' for i in ids)}")
    tgt = next(c for c in cols if c["name"] == (target or prof["suggested_target"]))
    task = task or tgt["task"]
    if target:
        points.append(f"예제 설정에 따라 `{tgt['name']}`을(를) 분석합니다 → {TASK_LABEL[task]}.")
    else:
        points.append(f"타겟 후보로 `{tgt['name']}`을(를) 골랐습니다 → {TASK_LABEL[task]} 문제로 보입니다.")
    if task == "classification" and tgt.get("top"):
        counts = [t["count"] for t in tgt["top"]]
        if len(counts) >= 2 and counts[0] / sum(counts) > 0.8:
            points.append(f"클래스 불균형이 큽니다 (최다 클래스 {_pct(counts[0] / sum(counts))}). 정확도보다 F1·AUC를 함께 보세요.")
    rec = "random_forest"
    return {"points": points, "recommended_algorithm": rec, "suggested_target": tgt["name"], "task": task}


def _ml_points(algo_id: str, task: str, r: dict, hp: dict) -> tuple[list[str], list[str]]:
    m, tm, base = r["metrics"], r.get("train_metrics", {}), r.get("baseline", {})
    points, sugg = [], []
    if task == "classification":
        acc = m["accuracy"]
        points.append(f"테스트 정확도 {_pct(acc)} — 가장 많은 클래스만 찍는 기준선({_pct(base['accuracy'])})보다 "
                      f"{(acc - base['accuracy']) * 100:+.1f}%p 입니다.")
        if "roc_auc" in m:
            auc = m["roc_auc"]
            level = "매우 좋음" if auc >= 0.9 else "좋음" if auc >= 0.8 else "보통" if auc >= 0.7 else "약함"
            points.append(f"ROC-AUC {auc:.3f} ({level}): 양성 클래스를 가려내는 능력입니다.")
        gap = tm.get("accuracy", acc) - acc
    else:
        r2 = m["r2"]
        points.append(f"테스트 R² {r2:.3f} — 타겟 변동의 {_pct(max(r2, 0))}를 설명합니다.")
        if base.get("rmse"):
            points.append(f"RMSE {m['rmse']:.4g}, 평균만 예측했을 때({base['rmse']:.4g})보다 오차가 "
                          f"{_pct(1 - m['rmse'] / base['rmse'])} 줄었습니다.")
        gap = tm.get("r2", r2) - r2
    if gap > 0.1:
        points.append(f"학습 성능이 테스트보다 {gap * 100:.0f}%p 높습니다 → 과적합 신호입니다.")
        if algo_id == "lightgbm":
            sugg.append(f"잎 수를 {max(4, int(hp.get('num_leaves', 31)) // 2)} 정도로 줄이거나 잎 최소 샘플 수를 늘려 보세요.")
        if algo_id == "svm":
            sugg.append("규제 강도 C를 낮추거나(예: 0.1~1) gamma를 줄여 경계를 부드럽게 해 보세요.")
        if algo_id == "knn":
            sugg.append(f"이웃 수 k를 {int(hp.get('n_neighbors', 5)) * 2} 정도로 늘려 보세요.")
        if algo_id in ("decision_tree", "xgboost"):
            sugg.append(f"최대 깊이를 {max(2, int(hp.get('max_depth', 6)) - 2)} 정도로 낮춰 보세요.")
        if algo_id == "random_forest":
            sugg.append("리프 최소 샘플 수를 5~10으로 늘리거나 최대 깊이를 제한해 보세요.")
        if algo_id == "xgboost":
            sugg.append("학습률을 낮추고(예: 0.05) 행·열 샘플링 비율을 0.8로 줄여 보세요.")
    if algo_id == "lightgbm" and (r.get("n_train") or 0) < 4 * int(hp.get("min_child_samples", 20)):
        points.append(f"학습 행이 {r.get('n_train')}개뿐이라 잎 최소 샘플 수({hp.get('min_child_samples')}) 때문에 트리가 거의 자라지 못합니다.")
        sugg.insert(0, "잎 최소 샘플 수를 3~5로 낮추거나, 작은 데이터에는 랜덤포레스트·선형 모델을 써 보세요.")
    fi = r.get("feature_importance") or []
    if fi:
        top = ", ".join(f"`{f['feature']}`" for f in fi[:3])
        points.append(f"예측에 가장 크게 기여한 변수: {top}")
    nxt = {"decision_tree": "랜덤포레스트", "random_forest": "XGBoost", "xgboost": "LightGBM", "lightgbm": "XGBoost",
           "svm": "랜덤포레스트", "knn": "SVM"}.get(algo_id, "랜덤포레스트")
    sugg.append(f"같은 설정으로 {nxt}와(과) 비교해 보세요. 실험 비교 탭에서 나란히 볼 수 있습니다.")
    return points, sugg


def _glm_points(algo_id: str, r: dict, hp: dict) -> tuple[list[str], list[str]]:
    points, sugg = [], []
    ms = r.get("model_stats", {})
    coefs = [c for c in r.get("coefficients", []) if c["term"] != "const"]
    sig = sorted((c for c in coefs if c["p_value"] < 0.05), key=lambda c: c["p_value"])
    if algo_id == "ols":
        points.append(f"학습 데이터 R² {ms.get('r2', 0):.3f}, 수정 R² {ms.get('adj_r2', 0):.3f}, "
                      f"테스트 R² {r['metrics']['r2']:.3f}")
        for c in sig[:4]:
            d = "증가" if c["coef"] > 0 else "감소"
            points.append(f"`{c['term']}`이(가) 1 늘 때 타겟이 평균 {abs(c['coef']):.4g} {d} (p={c['p_value']:.3g})")
        if hp.get("cov_type") == "nonrobust":
            sugg.append("잔차 그림에서 깔때기 모양(이분산)이 보이면 표준오차를 HC3로 바꿔 보세요.")
        sugg.append("비선형 관계가 의심되면 머신러닝 파트의 랜덤포레스트와 비교해 보세요.")
    else:
        m = r["metrics"]
        points.append(f"테스트 정확도 {_pct(m['accuracy'])}" + (f", ROC-AUC {m['roc_auc']:.3f}" if "roc_auc" in m else ""))
        pos = (r.get("classes") or ["", "양성"])[1]
        for c in sig[:4]:
            if "odds_ratio" in c:
                points.append(f"`{c['term']}` 1 증가 → '{pos}' 오즈 {c['odds_ratio']:.3g}배 (p={c['p_value']:.3g})")
            else:
                d = "높아짐" if c["coef"] > 0 else "낮아짐"
                points.append(f"`{c['term']}`이(가) 클수록 '{pos}' 확률이 {d} (p={c['p_value']:.3g})")
        sugg.append("임계값을 바꾸면 정밀도·재현율 균형이 달라집니다. 불균형 데이터라면 0.3~0.4도 시도해 보세요.")
    if not sig:
        points.append("유의수준 5%에서 유의한 계수가 없습니다.")
    return points, sugg


def _ttest_points(r: dict) -> tuple[list[str], list[str]]:
    t, m = r["test"], r["metrics"]
    g1, g2 = t["group_stats"]
    d = abs(m["cohens_d"])
    size = "큰" if d >= 0.8 else "중간" if d >= 0.5 else "작은" if d >= 0.2 else "매우 작은"
    points = [
        f"`{g1['group']}` 평균 {g1['mean']:.4g} (n={g1['n']}) vs `{g2['group']}` 평균 {g2['mean']:.4g} (n={g2['n']})",
        f"t = {m['t']:.3f}, 자유도 {m['df']:.1f}, p = {m['p_value']:.4g} → "
        + ("유의수준 {:.0%}에서 두 그룹 평균이 다르다고 볼 수 있습니다.".format(t["alpha"]) if t["reject"]
           else "유의수준 {:.0%}에서 차이가 있다고 말할 근거가 부족합니다.".format(t["alpha"])),
        f"효과크기 Cohen's d = {m['cohens_d']:.3f} ({size} 효과)",
    ]
    sugg = []
    if min(g1["n"], g2["n"]) < 30:
        sugg.append("표본이 작습니다. 정규성 가정이 의심되면 Mann-Whitney U 검정(다음 버전 추가 예정)도 고려하세요.")
    return points, sugg


def _anova_points(r: dict, hp: dict) -> tuple[list[str], list[str]]:
    t, m = r["test"], r["metrics"]
    stats = sorted(t["group_stats"], key=lambda g: -g["mean"])
    eta = m["eta_squared"]
    size = "큰" if eta >= 0.14 else "중간" if eta >= 0.06 else "작은" if eta >= 0.01 else "매우 작은"
    name = "F 검정" if hp.get("equal_var", True) else "Welch ANOVA"
    points = [
        f"그룹 {len(stats)}개 평균: " + ", ".join(f"`{g['group']}` {g['mean']:.4g} (n={g['n']})" for g in stats[:6]),
        f"{name}: F({m['df_num']:.0f}, {m['df_denom']:.1f}) = {m['F']:.3f}, p = {m['p_value']:.4g} → "
        + ("적어도 한 그룹의 평균이 다르다고 볼 수 있습니다." if t["reject"] else "그룹 평균이 다르다고 말할 근거가 부족합니다."),
        f"효과크기 eta² = {eta:.3f} ({size} 효과): 그룹이 `{r.get('value_name', '값')}` 변동의 {_pct(eta)}를 설명합니다."
        if r.get("value_name") else f"효과크기 eta² = {eta:.3f} ({size} 효과): 그룹이 전체 변동의 {_pct(eta)}를 설명합니다.",
    ]
    sig = [p for p in t.get("posthoc") or [] if p["p_adj"] < t["alpha"]]
    if t["reject"] and sig:
        points.append("Tukey 사후검정에서 차이가 유의한 쌍: " + ", ".join(f"`{p['pair']}` (차이 {p['diff']:+.4g}, " + ("p < 1e-12)" if p['p_adj'] < 1e-12 else f"p={p['p_adj']:.3g})") for p in sig[:5]))
    elif t["reject"]:
        points.append("전체 검정은 유의하지만 Tukey 사후검정에서 유의한 쌍은 없습니다 (차이가 여러 그룹에 고르게 퍼져 있음).")
    sugg = []
    sds = [g["sd"] for g in stats if g["sd"]]
    if hp.get("equal_var", True) and sds and max(sds) / min(sds) > 2:
        sugg.append("그룹 표준편차가 2배 넘게 차이 납니다. 등분산 가정을 끄고 Welch ANOVA로 다시 확인해 보세요.")
    if min(g["n"] for g in stats) < 15:
        sugg.append("작은 그룹이 있습니다. 정규성이 의심되면 순위 기반 검정(Kruskal-Wallis)도 고려하세요.")
    return points, sugg


def _mwu_points(r: dict) -> tuple[list[str], list[str]]:
    t, m = r["test"], r["metrics"]
    g1, g2 = t["group_stats"]
    rb = m["rank_biserial"]
    size = "큰" if abs(rb) >= 0.5 else "중간" if abs(rb) >= 0.3 else "작은" if abs(rb) >= 0.1 else "매우 작은"
    points = [
        f"`{g1['group']}` 중앙값 {g1['median']:.4g} (n={g1['n']}) vs `{g2['group']}` 중앙값 {g2['median']:.4g} (n={g2['n']})",
        f"U = {m['U']:.1f}, p = {m['p_value']:.4g} → "
        + ("두 그룹 값의 크기(순위)가 다르다고 볼 수 있습니다." if t["reject"] else "두 그룹 값의 크기가 다르다고 말할 근거가 부족합니다."),
        f"효과크기 순위이연 상관 = {rb:+.3f} ({size} 효과). "
        + (f"`{g1['group']}` 쪽 값이 더 큰 경향입니다." if rb > 0 else f"`{g2['group']}` 쪽 값이 더 큰 경향입니다." if rb < 0 else ""),
    ]
    return points, ["정규분포에 가깝다면 평균을 비교하는 t-검정과 결과를 나란히 비교해 보세요."]


MAIN_METRIC ={"classification": ("roc_auc", "accuracy"), "regression": ("r2",)}


def _cv_points(task: str, r: dict) -> tuple[list[str], list[str]]:
    """교차검증: 평균 ± 표준편차로 성능의 흔들림을 보고, 한 번의 테스트 점수가 운이었는지 판단."""
    cv = r.get("cv")
    if not cv:
        return [], []
    key = next((k for k in MAIN_METRIC.get(task, ()) if cv["mean"].get(k) is not None), None)
    if key is None:
        return [], []
    label = {"roc_auc": "ROC-AUC", "accuracy": "정확도", "r2": "R²"}[key]
    mean, sd = cv["mean"][key], cv["std"].get(key) or 0.0
    vals = [s[key] for s in cv["scores"] if s.get(key) is not None]
    points = [f"{cv['folds']}겹 교차검증 {label}: 평균 {mean:.3f} ± {sd:.3f} (조각별 {min(vals):.3f} ~ {max(vals):.3f})"]
    sugg = []
    test = r["metrics"].get(key)
    if test is not None and sd > 0:
        z = (test - mean) / sd
        if abs(z) <= 1.5:
            points.append(f"한 번 나눈 테스트 {label} {test:.3f}는 교차검증 범위 안에 있어, 분할 운에 크게 좌우되지 않은 점수입니다.")
        else:
            side = "높게" if z > 0 else "낮게"
            points.append(f"테스트 {label} {test:.3f}가 교차검증 평균보다 눈에 띄게 {side} 나왔습니다 → 이번 분할이 운이 "
                          f"{'좋았을' if z > 0 else '나빴을'} 수 있습니다. 성능은 교차검증 평균({mean:.3f})으로 보고하는 것이 안전합니다.")
    spread = max(vals) - min(vals)
    if spread > 0.1 or (abs(mean) > 1e-9 and sd / abs(mean) > 0.1):
        points.append(f"조각 사이 {label} 차이가 {spread:.3f}로 큽니다 → 데이터가 적거나 모델이 데이터 구성에 민감합니다.")
        sugg.append("모델을 단순하게(깊이 제한·규제 강화) 하거나 데이터를 늘려 보세요. 조각 수를 늘려 다시 확인해도 좋습니다.")
    return points, sugg


def _tuning_points(t: dict, algo: dict) -> tuple[list[str], list[str]]:
    label = {"roc_auc": "ROC-AUC", "accuracy": "정확도", "r2": "R²"}.get(t["scoring"], t["scoring"])
    best_t = next(x for x in t["trials"] if x["params"] == t["best_params"])
    cur_t = next(x for x in t["trials"] if x.get("current"))
    cur = t.get("current")
    gain = t["best"] - cur if cur is not None else float("inf")
    cur_txt = f"현재 설정 {cur:.4f} → 최적 {t['best']:.4f} ({gain:+.4f})" if cur is not None else \
        f"현재 설정은 교차검증에서 학습에 실패 → 최적 {t['best']:.4f}"
    points = [f"자동 탐색: 후보 {t['n_candidates']}개 조합을 학습 데이터 {t['folds']}겹 교차검증 {label}로 비교했습니다 "
              f"(테스트 데이터는 탐색에 쓰지 않음). {cur_txt}."]
    if t.get("n_failed"):
        points.append(f"학습에 실패한 조합 {t['n_failed']}개는 순위에서 제외했습니다 (데이터에 비해 설정이 맞지 않는 경우).")
    sugg = []
    changed = [f"`{k}` {cur_t['params'][k]} → {v}" for k, v in t["best_params"].items() if cur_t["params"].get(k) != v]
    if not changed:
        points.append("현재 설정이 후보 중 가장 좋았습니다. 하이퍼파라미터보다 피처·데이터를 바꿔 보는 편이 효과적일 수 있습니다.")
    else:
        points.append("바뀐 값: " + ", ".join(changed[:8]))
        if cur is not None and gain < (best_t.get("std") or 0):
            points.append(f"개선 폭({gain:.4f})이 교차검증 표준편차({best_t['std']:.4f})보다 작아, 기존 설정과 **사실상 비슷한 성능**입니다.")
    bounds = {h["key"]: (h.get("min"), h.get("max")) for h in algo["hyperparameters"]}
    # 후보의 끝값이면서 허용 범위 끝(예: 잎 최소 1, 비율 1.0)이나 특수값 0(제한 없음·자동)이 아닌 경우만: 바깥에 더 나은 값이 있을 수 있다
    edge = [k for k, v in t["best_params"].items() if k in t["search"] and len(t["search"][k]) > 2
            and isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0
            and v in (t["search"][k][0], t["search"][k][-1]) and v not in bounds.get(k, ())]
    if edge:
        sugg.append("최적값이 탐색 후보의 끝값입니다 (" + ", ".join(f"`{k}`={t['best_params'][k]}" for k in edge[:4])
                    + "). 그 바깥 값을 직접 넣어 한 번 더 확인해 보세요.")
    if t["n_candidates"] <= 11:
        sugg.append("조합을 20~40개로 늘리면 더 넓게 탐색합니다.")
    return points, sugg


def explain(spec, result: dict, tuning: dict | None = None) -> dict:
    a = spec.algo["id"]
    if a == "ttest":
        points, sugg = _ttest_points(result)
    elif a == "anova":
        points, sugg = _anova_points({**result, "value_name": spec.target}, spec.hyperparams)
    elif a == "mannwhitney":
        points, sugg = _mwu_points(result)
    elif a in ("ols", "logit"):
        points, sugg = _glm_points(a, result, spec.hyperparams)
    else:
        points, sugg = _ml_points(a, spec.task, result, spec.hyperparams)
    cp, cs = _cv_points(spec.task, result)
    if not result.get("cv") and spec.task != "test" and (result.get("n_train") or 0) + (result.get("n_test") or 0) < 2000:
        cs = ["데이터가 많지 않아 테스트 점수가 분할 운에 흔들릴 수 있습니다. 교차검증(5겹)을 켜고 다시 실행해 확인해 보세요."]
    tp, ts = _tuning_points(tuning, spec.algo) if tuning else ([], [])
    return {"points": spec.warnings + tp + points + cp, "suggestions": ts + cs + sugg}


def explain_error(error: str) -> dict:
    hints = []
    if "singular" in error.lower() or "perfect separation" in error.lower():
        hints.append("완전 분리 또는 다중공선성 문제입니다. 타겟을 거의 완벽히 예측하는 피처나 중복 피처를 빼 보세요.")
    if "memory" in error.lower():
        hints.append("메모리가 부족합니다. 피처 수나 트리 개수를 줄여 보세요.")
    if "제한 시간" in error:
        hints.append("트리 개수·부스팅 라운드를 줄이거나 데이터를 샘플링해 보세요.")
    return {"points": [f"실행 중 오류가 발생했습니다: {error}"], "suggestions": hints or ["로그 탭에서 전체 오류 메시지를 확인하세요."]}
