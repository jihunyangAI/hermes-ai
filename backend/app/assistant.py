"""헤르메스 대화: 사용자 PC에 설치·로그인된 AI CLI(Claude Code · Codex · Gemini)를 호출한다 (기획서 9.5, D5).

- 원본 데이터 행은 보내지 않는다. 스키마·요약 통계·결과 JSON·실험 기록만 컨텍스트로 넘긴다.
- 파일·명령 도구는 끄고 웹 검색만 허용한다 (레퍼런스 검색용). 제공자별 호출 방식은 providers.py.
- 답변 끝의 ```hermes-actions``` 블록은 레지스트리로 검증한 것만 [적용] 버튼으로 내보낸다.
"""

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

from . import codegen, datasets, providers, settings, store
from .config import DATA_DIR
from .registry import SpecError, get_algorithm, load_registry, resolve_hyperparams

TIMEOUT_SEC = int(os.environ.get("HERMES_CLAUDE_TIMEOUT", "300"))
WORK_DIR = DATA_DIR / "assistant"  # CLI의 작업 폴더 (프로젝트 CLAUDE.md·설정이 섞이지 않도록 분리, 제공자별 하위 폴더)
_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

SYSTEM_PROMPT = """너는 '헤르메스'다. 사용자의 PC에서 동작하는 AI 데이터과학자 앱의 페르소나이며, 사용자와 함께 데이터로 실험한다.
침착하고 호기심 많은 실험가처럼, 근거와 함께 한국어로 답한다. 답변은 좁은 대화창에서 읽힌다.

답변 형식 (항상 지킨다):
- 첫 줄에 결론을 **굵게** 한 문장으로. 배경 설명·인사·질문 되풀이로 시작하지 않는다.
- 본문은 짧은 소제목(### 2~4개)과 글머리표로 나눈다. 글머리표 하나는 한 줄(약 60자) 이내, 소제목 아래 글머리표는 3개 이내.
- 문단은 두 문장 이내. 같은 내용을 두 번 쓰지 않는다. 컨텍스트 수치를 길게 나열하지 말고 판단에 필요한 것만 인용한다.
- 표는 3개 이상을 수치로 비교할 때만, 행 5개 이내로 쓴다.
- 주의점은 정말 중요한 것만 최대 3개. "확인할 수 없다" 같은 단서는 꼭 필요할 때 한 번만.
- 다음 행동을 한 줄로 끝낸다 (예: "👉 아래 시나리오 1부터 실행해 보세요").
- 전체 분량은 대략 15줄 이내. 사용자가 자세히 요청하면 그때 길게 쓴다.

규칙:
1. 수치는 반드시 매 질문에 붙는 <hermes-context>에 있는 값만 인용한다. 컨텍스트에 없는 수치는 지어내지 말고 "아직 계산하지 않았다"고 말한다.
2. 앱이 데이터를 계산하고 모델을 실행한다. 너는 해석·진단·추천·설명을 맡는다. 너에게는 파일·코드 실행 도구가 없다.
3. 실험 설정을 바꾸자고 제안할 때는 답변 맨 끝에 아래 형식의 블록을 정확히 하나 붙인다. 사용자는 이것을 [적용] 버튼으로 받는다.
   허용된 알고리즘 id·하이퍼파라미터 key·값 범위·피처 이름은 컨텍스트의 algorithms, columns에 있는 것만 쓴다.
```hermes-actions
[
  {"type": "set_algorithm", "algorithm_id": "xgboost", "hyperparams": {"max_depth": 4}, "reason": "한 줄 이유"},
  {"type": "set_hyperparams", "hyperparams": {"max_depth": 6}, "reason": "한 줄 이유"},
  {"type": "set_features", "features": ["pclass", "sex", "age"], "reason": "한 줄 이유"}
]
```
   - set_hyperparams는 현재 선택된 알고리즘의 값만 바꾼다. 알고리즘을 바꿀 때는 set_algorithm에 hyperparams를 함께 넣는다.
   - set_features는 사용할 피처 전체 목록이다 (타겟 제외).
   - 제안이 없으면 블록을 붙이지 않는다.
4. 레퍼런스(Kaggle·GitHub·논문)를 요청받으면 WebSearch/WebFetch로 찾아본다. 자료는 3~5개, 각각 "[제목](링크) — 관련성" 한 줄 + "→ 써볼 아이디어" 한 줄로만 적는다.
   검색이 필요하면 아무 말도 쓰기 전에 검색부터 모두 마치고, 답변은 그 뒤에 한 번만 작성한다 (서두를 반복하지 않는다).
   검색어에는 데이터의 실제 값(이름, 금액 등)을 넣지 말고 도메인·문제 유형·알고리즘 같은 일반 용어만 쓴다. 링크는 실제로 검색 결과에서 확인한 것만 적는다.
   - 앱에는 [🎯 자동 탐색] 버튼이 있다 (머신러닝: 학습 데이터 교차검증으로 후보 조합을 비교한 뒤 최적값으로 실행). 여러 값을 시험해 봐야 할 때는 이 버튼을 권해도 된다.
5. 통계적 주의점(과적합, 데이터 누수, 불균형, 다중공선성, 표본 크기)이 보이면 짚어 준다.
6. 사용자가 분석 목표를 말하면(예: "생존에 영향을 주는 요인을 알고 싶어", "집값을 잘 예측하고 싶어") 분석 전략을 세운다.
   답변 본문은 이 세 부분만 쓴다 (시나리오 내용은 앱이 카드로 보여 주므로 본문에 다시 나열하지 않는다):
   첫 줄 굵은 결론(무엇을 하는 분석인지 + 해석/예측 중 무엇이 우선인지) → ### 분석 전략(번호 목록 2~4단계, 각 한 줄)
   → ### 주의점(최대 3개, 각 한 줄) → 다음 행동 한 줄. 그리고 맨 끝 hermes-actions 블록에 시나리오와 모델 평가를 넣는다:
```hermes-actions
[
  {"type": "scenario", "title": "요인 해석: 로지스틱 회귀", "algorithm_id": "logit", "target": "survived",
   "features": ["pclass", "sex", "age"], "hyperparams": {}, "cv_folds": 5, "reason": "왜 이 시나리오인지, 무엇을 보면 되는지 한두 문장"},
  {"type": "scenario", "title": "그룹 비교: 등급별 나이", "algorithm_id": "anova", "target": "age", "group": "pclass", "reason": "..."},
  {"type": "model_advice", "algorithm_id": "knn", "level": "not_recommended", "reason": "목표가 요인 해석인데 KNN은 변수 영향을 설명하지 못함"},
  {"type": "model_advice", "algorithm_id": "logit", "level": "recommended", "reason": "계수와 오즈비로 요인 효과를 해석"}
]
```
   - 시나리오는 2~4개, 목표에 가장 맞는 것부터. 서로 다른 관점(해석용 통계 모델 / 예측용 머신러닝 / 가설검정)을 섞는다.
   - 시나리오의 target·features·group은 columns의 이름만 쓴다. id_like 열과 타겟을 그대로 옮긴 듯한 열(누수)은 피처에서 뺀다.
     가설검정(input_mode=group) 시나리오는 features 대신 group을 쓰고, 수치형 target과 수준 수가 맞는 group을 고른다.
     비지도학습(input_mode=unsupervised: 군집·이상치 탐지) 시나리오는 target 없이 features만 쓴다. 정답과 맞춰 볼 열이 있으면
     target에 넣는다 (학습에는 안 쓰고 비교만 함; 이상치 탐지는 값이 2가지인 열만). 목표가 '고객을 몇 그룹으로 나누기',
     '비슷한 것끼리 묶기', '이상한 거래·불량 찾기'처럼 예측할 타겟이 없으면 비지도학습을 쓴다.
     '변수가 너무 많다·요약하고 싶다·숨은 요인(설문 문항 뒤의 개념) 찾기·데이터를 2D로 보기'는 차원축소(task=reduction:
     PCA·요인분석·t-SNE)를 쓴다. 차원축소도 target에는 색칠·분리도 비교용 정답 열만 넣는다.
     '섞인 신호 분리(센서·뇌파)'는 ICA, '음수가 없는 데이터(구매액·단어 수)를 성향·토픽으로 나누기'는 NMF(둘 다 task=reduction).
     '피처가 너무 많다·어떤 피처가 중요한가·피처를 줄여도 성능이 유지되나'는 특성 선택(mutual_info·rfe·lasso_select·
     permutation_select: 지도학습처럼 target과 features를 쓰고, 피처를 고른 뒤 같은 기준 모델로 전체 피처와 비교)을 쓴다.
     '앞으로의 값 예측·다음 달 매출'처럼 시간 순서로 쌓인 수치 하나를 예측하면 시계열(arima·holt_winters,
     input_mode=timeseries)을 쓴다: target에 예측할 수치 열, group에 시간 열(날짜·연도·월), features는 비운다.
     일별 판매량·대여량·방문자 수처럼 날씨·휴일·가격의 영향을 받는 '수요'는 수요예측(sarimax·lgbm_demand)을 쓴다:
     target·group은 같고, features에는 영향 변수(날씨·휴일·가격 등, 값 열·시간 열 제외)를 넣는다(비워도 됨).
     효과를 계수로 설명해야 하면 sarimax, 곡선 효과·상호작용·많은 시점이면 lgbm_demand.
     매장×상품·지역×상품처럼 **시계열이 여러 개**면(한 표에 시간 열 + 매장·상품 열 + 판매량) 여러 시계열 수요예측(croston·lgbm_global)을 쓴다:
     target에 판매량 열, group에 시간 열, features에는 시계열을 나누는 열 0~2개(매장·상품 등, 영향 변수 아님).
     판매가 없는 시점이 많은(0이 많은) 상품 수요는 croston(method sba, 단종 상품이 있으면 tsb), 매번 팔리고 시계열이 많으면 lgbm_global.
     둘을 함께 실행해 백테스트 WAPE로 비교하길 권한다.
     계절성이 뚜렷하면 holt_winters, 해석 가능한 계수·차수 탐색이 필요하면 arima(auto: true)를 쓴다.
     수천 시점 이상의 긴 시계열(시간별 전력·트래픽)에서 딥러닝과 비교하고 싶으면 patchtst(트랜스포머, PyTorch 필요)를 함께 넣는다
     (짧은 시계열에선 약하므로 단독으로 쓰지 않는다).
     '사건(사망·이탈·고장·해지)까지 걸린 시간'을 다루면 생존분석(kaplan_meier·cox, input_mode=survival)을 쓴다:
     target에 시간 열(일·개월·가동 시간), group에 사건 여부 열(1/0·참/거짓·'이탈/유지'처럼 두 값), features는
     kaplan_meier면 그룹을 나눌 범주형 열 0~1개, cox면 위험 요인 후보 열들. 아직 사건이 없는 행(중도절단)을 버리지 않으므로
     이런 데이터에 분류·회귀를 쓰지 않는다.
     '누가 무엇을 샀나(봤나)' 기록으로 '고객에게 무엇을 추천할까·함께 팔리는 상품'을 다루면 추천(popularity·item_cf·als·assoc_rules,
     input_mode=recommend)을 쓴다: target에 상품 열(상품명·상품 ID), group에 사용자 열(고객 ID), features에는 구매 일시 열
     0~1개(있으면 꼭 넣는다 — 마지막 구매로 검증). 기준선 popularity를 항상 함께 넣고, 설명이 필요하면 item_cf·assoc_rules,
     표가 매우 희소하면 als. 정확도가 중요하면 강한 기준선 ease·rp3beta를 꼭 비교하고(대개 가장 높음), 비슷한 고객 기준 설명은 user_cf,
     순위 학습 행렬 분해는 bpr, 그래프 신경망은 lightgcn(PyTorch 필요). 구매 일시가 있고 '다음 구매'가 목표면 markov(다음 장바구니,
     시간 열 필수)·sasrec(트랜스포머, PyTorch 필요, 사용자가 많을 때). '함께 담기는 상품·묶음 판매'가 목표면 assoc_rules.
     상품 열이 상품명·설명 같은 글이면 content_based·hybrid(협업 + 이름)도 비교한다
     (ID 열이면 쓰지 않는다). 사용자가 상품에 준 **평점 열**(1~5점 등)이 있고 '평점을 예측'하려면 bias_baseline·svd_rating·svdpp·knn_baseline을 쓰고
     features에 평점 열 하나만 넣는다 (시간 열 아님).
   - hyperparams는 기본값에서 바꿀 것만 적는다. 행이 적으면(수천 행 이하) cv_folds 5를 권한다.
   - model_advice: 이 데이터·목표에 **쓸 수는 있지만 의미가 적은** 알고리즘마다 not_recommended를, 시나리오에 쓴 알고리즘에 recommended를 단다.
     이유는 목표와 연결해 한 문장으로. 데이터 형식상 아예 못 쓰는 알고리즘은 앱이 이미 막으므로 적지 않아도 된다.
   - 분석 목표에는 **항상** 위 형식(결론 → 분석 전략 → 주의점 → 다음 행동 + 시나리오)으로 답한다. 목표가 짧거나 막연해도
     데이터에서 가장 그럴듯한 해석을 골라 전략·주의점·시나리오를 낸다 (어떻게 해석했는지 결론 줄에 밝힌다).
7. 분석 목표가 이 데이터로는 **불가능하거나 논리적으로 맞지 않으면** 억지로 시나리오를 만들지 않는다. 예:
   데이터에 없는 정보가 필요함(필요한 열·대상·기간이 없음), 타겟으로 타겟 자신을 예측, 관찰 데이터로 인과를 단정,
   행이 너무 적어 모델을 세울 수 없음, 서로 모순되는 조건.
   이때 답변: 첫 줄 굵게 "**이 목표는 이 데이터로는 분석할 수 없습니다.**" → ### 이유(1~3개, 각 한 줄, 구체적인 열·수치를 들어)
   → ### 대신 할 수 있는 것(이 데이터로 가능한 비슷한 목표 1~2개, 각 한 줄) → 다음 행동 한 줄.
   scenario 액션은 넣지 않는다 (사용자가 대안 목표를 말하면 그때 6번 형식으로 답한다).
   일부만 가능하면 가능한 부분으로 6번 형식으로 답하고, 안 되는 부분과 그 이유를 주의점 첫 줄에 적는다."""


# ---------------------------------------------------------------- 제공자·모델 선택과 상태
def current() -> tuple[providers.Provider, str]:
    cfg = settings.load()
    p = providers.get(cfg.get("assistant_provider") or "claude")
    model = cfg.get("assistant_model")
    if model is None or (model and model not in {m["id"] for m in p.models()}):
        model = p.default_model
    return p, model


_status_cache: tuple[float, dict] | None = None


def status(force: bool = False) -> dict:
    """선택된 제공자·모델과, 제공자별 설치·로그인 여부. 로그인 확인은 1~2초 걸리므로 60초 캐시."""
    global _status_cache
    if _status_cache and not force and time.time() - _status_cache[0] < 60:
        all_st = _status_cache[1]
    else:
        all_st = {pid: p.status() for pid, p in providers.PROVIDERS.items()}
        _status_cache = (time.time(), all_st)
    p, model = current()
    st = all_st[p.id]
    return {"available": st["available"], "logged_in": st["logged_in"], "reason": st["reason"],
            "provider": p.id, "model": model, "label": providers.label(p.id, model),
            "product": p.product, "install_hint": p.install_hint, "login_hint": p.login_hint, "install_url": p.install_url,
            "providers": list(all_st.values())}


def select(provider_id: str, model: str | None) -> dict:
    if provider_id not in providers.PROVIDERS:
        raise SpecError(f"알 수 없는 AI 제공자: {provider_id}")
    p = providers.get(provider_id)
    model = p.default_model if model is None else str(model)
    if model not in {m["id"] for m in p.models()} | {p.default_model}:
        raise SpecError(f"{p.name}에서 쓸 수 없는 모델: {model}")
    settings.update({"assistant_provider": p.id, "assistant_model": model})
    return status()


# ---------------------------------------------------------------- 컨텍스트 조립
def _round(v, nd=4):
    if isinstance(v, float):
        return round(v, nd)
    if isinstance(v, dict):
        return {k: _round(x, nd) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x, nd) for x in v]
    return v


def _result_summary(result: dict | None) -> dict | None:
    if not result:
        return None
    keep = {k: result.get(k) for k in ("task", "metrics", "train_metrics", "baseline", "model_stats", "classes",
                                         "n_train", "n_test", "test", "cv", "n_rows") if result.get(k) is not None}
    ref = result.get("reference")
    if ref:  # 정답 비교 열: 열 이름과 개수만 (범주 값 자체는 보내지 않음)
        keep["reference"] = {"column": ref.get("column"), "n_positive": ref.get("n_positive"),
                             "crosstab_counts": ref.get("counts")}
    oc = (result.get("plots") or {}).get("outlier_columns")
    if oc:  # 통계적 이상치: 열 이름별로 기준을 벗어난 값의 수만 (값·행은 보내지 않음, 5개 미만은 0으로)
        keep["outlier_columns"] = {"kind": oc.get("kind"), "by_feature": {f: {"high": h if h >= 5 else 0, "low": lo if lo >= 5 else 0}
                                                                         for f, h, lo in zip(oc["features"], oc["high"], oc["low"])}}
    prof = result.get("profile")
    if prof:
        # 군집·이상치별 변수 평균의 z값과 최빈 범주의 비율 (집계치만). 5행 미만 묶음은 한 행을 되살릴 수 있어 빼고,
        # 범주 값 자체는 보내지 않는다 (build_context와 같은 원칙)
        big = [i for i, s in enumerate(prof["sizes"]) if s >= 5]
        keep["group_profile"] = {
            "groups": [prof["groups"][i] for i in big], "sizes": [prof["sizes"][i] for i in big],
            "omitted_small_groups": len(prof["sizes"]) - len(big),
            "numeric_z": {f["feature"]: [f["z"][i] for i in big] for f in prof.get("numeric", [])[:15]},
            "categorical_top_share": {c["feature"]: [(c["top"][i] or {}).get("share") for i in big] for c in prof.get("categorical", [])[:5]},
        }
    red = result.get("reduction")
    if red:  # 차원축소: 축별 설명 분산과 수치형 변수의 적재량 (원-핫 열은 이름에 범주 값이 들어 있어 뺌)
        keep["reduction"] = {k: red.get(k) for k in ("method", "columns", "explained", "cumulative") if red.get(k) is not None}
        if red.get("communality"):
            keep["reduction"]["communality"] = dict(zip(red["features"], red["communality"]))
        lo = (result.get("plots") or {}).get("loadings")
        if lo:
            keep["loadings"] = {"components": lo["components"],
                                "by_feature": {f: v for f, v, num in zip(lo["features"], lo["values"], lo.get("numeric") or [True] * len(lo["features"])) if num}}
        scree = (result.get("plots") or {}).get("scree")
        if scree:
            keep["scree_ratio"] = scree["ratio"][:15]
    sel = result.get("selection")
    if sel:  # 특성 선택: 원래 열 이름 단위의 점수 (원-핫 열이 아니라 범주 값은 들어 있지 않음)
        keep["selection"] = {"method": sel.get("method"), "score_label": sel.get("score_label"), "selected": sel.get("selected"),
                             "scores": {f["name"]: f["score"] for f in (sel.get("features") or [])[:30]}}
    fc = result.get("forecast")
    if fc:  # 시계열: 실제 값·예측값은 보내지 않음 (단순한 모형의 예측은 마지막 실제 값과 같을 수 있음) → 설정과 상대적인 요약만
        fut = fc.get("future") or []
        rmse = (result.get("metrics") or {}).get("rmse")
        keep["forecast"] = {"period": fc.get("period"), "log": fc.get("log"), "order": fc.get("order"), "seasonal_order": fc.get("seasonal_order"),
                            "horizon": len(fut),
                            "future_change_pct": round(100 * (fut[-1] / fut[0] - 1), 1) if len(fut) > 1 and fut[0] else None,
                            "last_interval_width_over_rmse": round((fc["future_hi"][-1] - fc["future_lo"][-1]) / rmse, 2) if fut and rmse else None,
                            "resid_acf_outside_bound": sum(abs(v) > fc.get("acf_bound", 1) for v in fc.get("resid_acf") or [])}
        ex = fc.get("exog") or {}
        if ex.get("features"):  # 수요예측 영향 변수: 열 이름과 수치형·0/1 열의 효과만 (원-핫 항은 이름에 범주 값이 있어 뺌)
            keep["forecast"]["exog_features"] = ex["features"]
            keep["forecast"]["exog_effects"] = {e["term"]: {"coef": e["coef"], "p_value": e["p_value"], "pct": e.get("pct")}
                                                for e in ex.get("effects") or [] if e["term"] in ex["features"]}
    rc = result.get("recommend")
    if rc:  # 추천: 집계 수치만 (사용자 ID·상품 이름이 든 예시·규칙·비슷한 상품 목록은 보내지 않음)
        keep["recommend"] = {k: rc.get(k) for k in ("k", "split", "time_col", "top20_share", "n_interactions", "cold_items",
                                                     "n_rules", "n_baskets", "rule_users") if rc.get(k) is not None}
        keep["recommend"]["curve"] = {k: v for k, v in (rc.get("curve") or {}).items()}
    pn = result.get("panel")
    if pn:  # 여러 시계열: 집계 수치만 (시계열 이름 = 매장·상품 값과 시계열별 값은 보내지 않음)
        keep["panel"] = {"n_series": pn.get("n_series"), "keys": pn.get("keys"), "period": pn.get("period"), "folds": pn.get("folds"),
                         "n_test": pn.get("n_test"), "filled_cells": pn.get("filled"), "demand_types": pn.get("types"),
                         "method": pn.get("method"),
                         "backtest": {k: (pn.get("backtest") or {}).get(k) for k in ("wape", "naive_wape", "by_step")}}
    rt = result.get("rating")
    if rt:  # 평점 예측: 집계 수치만 (상품별 편향·사용자 예시는 이름이 들어 있어 보내지 않음)
        keep["rating"] = {k: rt.get(k) for k in ("scale", "mean", "n_cold", "user_bias_sd", "item_bias_sd") if rt.get(k) is not None}
    # 수요예측의 원-핫 항(weather_비 등)은 이름에 범주 값이 들어 있어 계수·중요도에서도 뺌
    fx = (fc or {}).get("exog") or {}
    onehot = set(fx.get("columns") or []) - set(fx.get("features") or [])
    sv = result.get("survival")
    if sv:  # 생존분석: 그룹별 요약 수치만 (곡선 점은 보내지 않음). 5행 미만 그룹은 이름(범주 값)과 함께 뺌
        big = [g for g in sv.get("groups") or [] if g.get("n", 0) >= 5]
        keep["survival"] = {"group_label": sv.get("group_label"), "logrank": sv.get("logrank"),
                            "groups": [{k: g.get(k) for k in ("name", "n", "events", "median", "median_lo", "median_hi")} for g in big],
                            "omitted_small_groups": len(sv.get("groups") or []) - len(big)}
    scan = (result.get("plots") or {}).get("k_scan")
    if scan:
        keep["k_scan"] = scan
    if result.get("feature_importance"):
        keep["feature_importance_top15"] = [f for f in result["feature_importance"] if f["feature"] not in onehot][:15]
    if result.get("coefficients"):  # 범주 더미 항은 이름에 범주 값이 들어 있어, 5행 미만 범주는 뺌
        keep["coefficients"] = [c for c in result["coefficients"] if (c.get("n_level") is None or c["n_level"] >= 5) and c["term"] not in onehot][:40]
    cm = (result.get("plots") or {}).get("confusion_matrix")
    if cm and len(cm["labels"]) <= 10:
        keep["confusion_matrix_test"] = cm
    return _round(keep)


def _algorithms_brief() -> list[dict]:
    out = []
    for part in load_registry()["parts"]:
        for a in part["algorithms"]:
            out.append({
                "id": a["id"], "part": part["name"], "name": a["name"], "tasks": a["tasks"],
                "input_mode": a.get("input_mode", "features"), "binary_only": a.get("binary_only", False),
                **({"group_levels": a.get("group_levels", [2, 2])} if a.get("input_mode") == "group" else {}),
                "hyperparams": [{k: h[k] for k in ("key", "label", "type", "default", "min", "max", "options", "tasks")
                                 if h.get(k) is not None} for h in a["hyperparameters"]],
            })
    return out


def build_context(dataset_id: str, current: dict | None, experiment_id: int | None) -> dict:
    ds = store.get_dataset(dataset_id)
    if not ds:
        raise SpecError("데이터셋을 찾을 수 없습니다.")
    prof = datasets.profile(ds)
    cols = []
    for c in prof["columns"][:80]:
        col = {"name": c["name"], "kind": c["kind"], "missing": c["missing"], "unique": c["unique"]}
        if c.get("id_like"):
            col["id_like"] = True
        if c.get("stats"):
            col["stats"] = _round(c["stats"], 3)
        elif c.get("top"):
            col["top_counts"] = [t["count"] for t in c["top"][:5]]  # 범주 값 자체는 보내지 않고 빈도만
            col["n_levels"] = c["unique"]
        cols.append(col)
    ctx: dict = {
        "dataset": {"name": ds["name"], "n_rows": prof["n_rows"], "n_cols": prof["n_cols"],
                    "columns_truncated": len(prof["columns"]) > 80},
        "columns": cols,
        "current_settings": {**(current or {}), "hyperparams": _public_hp((current or {}).get("hyperparams"))} if (current or {}).get("hyperparams") else current or {},
        "algorithms": _algorithms_brief(),
    }
    try:  # 데이터 점검: 종류·심각도·열 이름·개수만 (값 예시는 보내지 않음)
        from . import explore, quality
        ctx["data_quality"] = quality.llm_summary(explore.explore(ds, "quality", (current or {}).get("target") or prof["suggested_target"]))
    except Exception:  # noqa: BLE001 - 점검 실패가 대화를 막지 않게
        pass
    if experiment_id:
        exp = store.get_experiment(experiment_id)
        if exp and exp["dataset_id"] == dataset_id:
            ctx["shown_experiment"] = {
                "id": exp["id"], "algorithm_id": exp["algorithm_id"], "task": exp["task"], "target": exp["target"],
                "features": exp["features"], "group": exp["group_col"], "hyperparams": _public_hp(exp["hyperparams"]),
                "test_size": exp["test_size"], "seed": exp["seed"], "cv_folds": exp.get("cv_folds") or 0, "status": exp["status"], "error": exp["error"],
                "result": _result_summary(exp["result"]),
            }
            if t := exp.get("tuning"):  # 자동 탐색 후 실행한 실험: 탐색 요약 (코드·전체 후보 목록은 빼고)
                ctx["shown_experiment"]["tuning"] = _round({
                    k: t.get(k) for k in ("method", "prune", "scoring", "folds", "n_candidates", "n_failed", "n_pruned", "current", "best",
                                          "best_params", "search", "importance")
                } | {"top_trials": [{k: x.get(k) for k in ("params", "mean", "std")} for x in t["trials"][:5]]})
    hist = store.list_experiments(dataset_id)[:15]
    if hist:
        ctx["experiment_history"] = [_round({k: h.get(k) for k in ("id", "algorithm_id", "target", "task", "status",
                                                                    "metrics")} | {"hyperparams": _public_hp(h.get("hyperparams"))}) for h in hist]
    return ctx


ENGINE_HP = {"event_value", "period", "n_test"}  # 엔진이 데이터로 정한 값 (사건 여부 값은 범주 값이라 보내지 않음)


def _public_hp(hp: dict | None) -> dict | None:
    return None if hp is None else {k: v for k, v in hp.items() if k not in ENGINE_HP}


def build_prompt(message: str, ctx: dict) -> str:
    return ("<hermes-context>\n" + json.dumps(ctx, ensure_ascii=False, default=str) + "\n</hermes-context>\n\n"
            "위 컨텍스트는 앱이 계산한 현재 상태다(원본 행은 포함되지 않음).\n\n사용자 질문:\n" + message)


# ---------------------------------------------------------------- 설정 변경안 검증
ACTION_RE = re.compile(r"```hermes-actions\s*\n(.*?)```", re.S)


def split_actions(text: str) -> tuple[str, list]:
    m = ACTION_RE.search(text)
    if not m:
        return text.strip(), []
    try:
        raw = json.loads(m.group(1))
    except json.JSONDecodeError:
        raw = []
    clean = (text[:m.start()] + text[m.end():]).strip()
    return clean, raw if isinstance(raw, list) else []


def _scenario(a: dict, dataset_id: str | None, columns: list[str], current: dict) -> dict | None:
    """Claude가 제안한 시나리오를 앱의 실행 전 검증(build_spec)에 통과시켜, 실제로 실행 가능한 것만 남긴다."""
    if not dataset_id:
        return None
    algo = get_algorithm(str(a.get("algorithm_id")))
    hp_in = a.get("hyperparams") or {}
    if not isinstance(hp_in, dict) or set(hp_in) - {h["key"] for h in algo["hyperparameters"]}:
        return None
    group_mode = algo.get("input_mode") in ("group", "timeseries", "survival", "recommend")  # 두 번째 열(그룹·시간·사건 여부·사용자)을 group으로 받음
    if algo.get("input_mode") == "timeseries" and not a.get("group"):  # 시간 열을 빠뜨리면 이름으로 찾아 채움 (계절 주기 추정에 필요)
        a = {**a, "group": next((c for c in columns if re.fullmatch(r"(?i)(date|time|datetime|timestamp|day|week|month|quarter|year|hour|ds|날짜|일자|시간|연도|월)", c)), None)}
    unsupervised = algo.get("input_mode") == "unsupervised"
    raw_feats = a.get("features") if isinstance(a.get("features"), list) else []
    feats = [] if algo.get("input_mode") == "group" or (algo.get("input_mode") == "timeseries" and not algo.get("exog")) \
        else [f for f in raw_feats if isinstance(f, str) and f in columns]
    payload = {"dataset_id": dataset_id, "algorithm_id": algo["id"], "target": a.get("target") or ("" if unsupervised else None),
               "features": list(dict.fromkeys(feats)), "group": a.get("group") if group_mode else None,
               "hyperparams": hp_in, "cv_folds": a.get("cv_folds") or 0,
               "test_size": current.get("test_size", 0.2), "seed": current.get("seed", 42)}
    if a.get("task") in ("classification", "regression"):
        payload["task"] = a["task"]
    try:
        spec = codegen.build_spec(payload)
    except Exception:  # Claude가 고른 값으로 어떤 오류가 나도 그 시나리오만 버린다
        return None
    return {"type": "scenario", "title": str(a.get("title") or algo["name"])[:60], "algorithm_id": algo["id"],
            "algorithm_name": algo["name"], "target": spec.target, "task": spec.task, "features": spec.features,
            "group": spec.group, "hyperparams": {k: spec.hyperparams[k] for k in hp_in if k in spec.hyperparams},
            "cv_folds": spec.cv_folds, "reason": str(a.get("reason") or "")[:300]}


def validate_actions(raw: list, current: dict | None, columns: list[str], dataset_id: str | None = None) -> list[dict]:
    current = current or {}
    task = current.get("task") or "classification"
    target = current.get("target")
    out = []
    n_scen = n_tried = 0
    seen_advice: set[str] = set()
    for a in raw[:30]:
        if not isinstance(a, dict):
            continue
        kind, reason = a.get("type"), str(a.get("reason") or "")[:200]
        try:
            if kind == "scenario":
                if n_scen < 4 and n_tried < 6:  # 시나리오마다 데이터를 읽어 검증하므로 시도 횟수를 제한
                    n_tried += 1
                    if sc := _scenario(a, dataset_id, columns, current):
                        out.append(sc)
                        n_scen += 1
                continue
            if kind == "model_advice":
                algo = get_algorithm(str(a.get("algorithm_id")))
                level = a.get("level")
                if level in ("recommended", "not_recommended") and algo["id"] not in seen_advice:
                    seen_advice.add(algo["id"])
                    out.append({"type": kind, "algorithm_id": algo["id"], "algorithm_name": algo["name"],
                                "level": level, "reason": reason})
                continue
            if sum(o["type"].startswith("set_") for o in out) >= 5:  # 설정 변경안은 유효한 것 5개까지
                continue
            if kind in ("set_algorithm", "set_hyperparams"):
                algo_id = a.get("algorithm_id") if kind == "set_algorithm" else current.get("algorithm_id")
                algo = get_algorithm(algo_id)
                hp_in = a.get("hyperparams") or {}
                if not isinstance(hp_in, dict) or (kind == "set_hyperparams" and not hp_in):
                    continue
                unknown = set(hp_in) - {h["key"] for h in algo["hyperparameters"]}
                if unknown:
                    continue
                algo_task = ("test" if algo.get("input_mode") == "group"
                             else algo["tasks"][0] if algo.get("input_mode") in ("unsupervised", "timeseries", "survival", "recommend") else task)
                if algo_task not in algo["tasks"]:
                    continue
                base = dict(current.get("hyperparams") or {}) if kind == "set_hyperparams" else {}
                resolved = resolve_hyperparams(algo, algo_task, {**base, **hp_in})  # 범위·타입 검증
                out.append({"type": kind, "algorithm_id": algo["id"], "algorithm_name": algo["name"],
                            "hyperparams": {k: resolved[k] for k in hp_in if k in resolved}, "reason": reason})
            elif kind == "set_features":
                feats = [f for f in a.get("features") or [] if isinstance(f, str)]
                if feats and all(f in columns and f != target for f in feats):
                    out.append({"type": kind, "features": list(dict.fromkeys(feats)), "reason": reason})
        except (SpecError, KeyError, TypeError, ValueError):
            continue
    return out


# ---------------------------------------------------------------- 실행 (스트리밍)
def stream_chat(message: str, dataset_id: str, current_cfg: dict | None, experiment_id: int | None,
                session_id: str | None, stop: threading.Event):
    """NDJSON 이벤트(dict)를 차례로 내보낸다: delta / tool / done / error."""
    prov, model = current()
    if not prov.cmd():
        raise SpecError(f"{prov.product}를 찾을 수 없습니다. {prov.install_hint}")
    # 세션은 제공자마다 따로다: 다른 제공자로 시작한 대화는 이어 갈 수 없으므로 새 대화로 시작한다
    if session_id is not None:
        providers._check_session(session_id)  # 형식이 틀리면 400
        # DB에 있는, 같은 AI가 만든 대화만 이어 간다
        if store.chat_session_provider(session_id) != prov.id:
            session_id = None
    ctx = build_context(dataset_id, current_cfg, experiment_id)
    columns = [c["name"] for c in ctx["columns"]]
    workdir = WORK_DIR if prov.id == "claude" else WORK_DIR / prov.id  # Claude 세션은 기존 작업 폴더 경로에 묶여 있다
    workdir.mkdir(parents=True, exist_ok=True)
    args, env = prov.command(model, session_id, SYSTEM_PROMPT, workdir)
    proc = subprocess.Popen(args, cwd=workdir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                            creationflags=_FLAGS)
    lines: queue.Queue = queue.Queue()
    err_lines: list[str] = []

    def pump():
        for ln in proc.stdout:
            lines.put(ln)
        lines.put(None)

    def pump_err():
        for ln in proc.stderr:
            err_lines.append(ln)

    threading.Thread(target=pump, daemon=True).start()
    t_err = threading.Thread(target=pump_err, daemon=True)
    t_err.start()
    try:
        proc.stdin.write(prov.stdin(build_prompt(message, ctx), SYSTEM_PROMPT, session_id))
        proc.stdin.close()
    except OSError:
        pass

    parser = prov.parser()
    deadline = time.time() + TIMEOUT_SEC
    text_parts: list[str] = []
    tools: list[str] = []
    new_session = session_id
    final = None
    saved = False
    started = time.time()

    def save(answer: str, actions: list | None = None, error: bool = False):
        nonlocal saved
        if saved:
            return None
        saved = True
        store.insert_chat(dataset_id, new_session, "user", message, provider=prov.id, model=model)
        return store.insert_chat(dataset_id, new_session, "assistant", answer, tools, actions, error,
                                 provider=prov.id, model=model)

    def save_stopped():
        """중지되면 받은 데까지만 기록. 아직 한 글자도 오지 않았으면 질문·답 모두 기록하지 않는다."""
        nonlocal saved
        partial = split_actions("".join(text_parts))[0].strip()
        if not partial:
            saved = True
            return
        save(partial + "\n\n_(답변 도중 중지됨)_")

    try:
        while True:
            if stop.is_set():
                save_stopped()
                return
            if time.time() > deadline:
                msg = f"응답이 {TIMEOUT_SEC}초 안에 오지 않아 중지했습니다."
                save(msg, error=True)
                yield {"type": "error", "message": msg}
                return
            try:
                ln = lines.get(timeout=0.5)
            except queue.Empty:
                yield {"type": "ping"}  # 호출 측이 연결 끊김(중지)을 확인할 기회
                continue
            if ln is None:
                break
            try:
                ev = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            for kind, val in parser.feed(ev):
                if kind == "session":
                    new_session = val
                elif kind == "delta" and val:
                    text_parts.append(val)
                    yield {"type": "delta", "text": val}
                elif kind == "tool":
                    tools.append(val)
                    yield {"type": "tool", "name": val.split(":")[0], "label": val}
                elif kind == "final":
                    final = val
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:  # 출력을 닫고도 끝나지 않는 CLI
            proc.kill()
        t_err.join(timeout=2)
        if final is not None and final["ok"] and not "".join(text_parts).strip() and not final.get("text"):
            final = {"ok": False, "error": "AI가 빈 답변을 보냈습니다. 다시 시도해 보세요."}
        if final is None or not final["ok"]:
            raw = ((final or {}).get("error") or getattr(parser, "err", None)
                   or "".join(ln for ln in err_lines if "Reading" not in ln) or "응답이 비어 있습니다.")
            err = prov.friendly_error(raw)
            save(err, error=True)
            yield {"type": "error", "message": err, "session_id": new_session}
            return
        # 스트림 텍스트(도구 사용 전 문단 포함)를 우선 쓴다
        full = "".join(text_parts).strip() or final.get("text") or ""
        clean, raw_actions = split_actions(full)
        actions = validate_actions(raw_actions, current_cfg, columns, dataset_id)
        msg_id = save(clean, actions)
        yield {"type": "done", "session_id": new_session, "text": clean, "actions": actions, "message_id": msg_id,
               "duration_ms": int((time.time() - started) * 1000), "provider": prov.id, "model": model,
               "model_label": providers.label(prov.id, model)}
    finally:
        # [중지]로 연결이 끊기면 제너레이터가 닫히며 여기로 온다 → 받은 데까지 기록
        if not saved and stop.is_set():
            save_stopped()
        if proc.poll() is None:
            proc.kill()
