# 헤르메스(Hermes) — AI 데이터과학자 기획서

> "데이터를 주면, 헤르메스가 실험한다."

| 항목 | 내용 |
|---|---|
| 문서 버전 | v0.1 (초안) |
| 작성일 | 2026-12-02 |
| 제품명 | Hermes (헤르메스) |
| 형태 | **Windows PC 설치형** 데이터 분석·모델링 실험 솔루션 (데스크톱 앱) |
| 플랫폼 | Windows 10 (22H2) / 11, 64비트(x64) |

---

## 1. 개요

### 1.1 한 줄 정의
헤르메스는 사용자가 **데이터를 올리고 → 타겟을 고르고 → 알고리즘과 하이퍼파라미터를 정한 뒤 → 실행**하면, 모델을 학습·평가하고 **같은 결과를 재현하는 R / Python 소스코드**와 **시각화**를 함께 내주는 AI 데이터과학자다.

### 1.2 배경과 문제
- 통계·머신러닝 모델을 데이터에 적용하려면 코드 작성, 전처리, 평가, 시각화를 각각 따로 해야 한다.
- 비개발자·입문자는 R/Python 문법에서 막히고, 숙련자도 같은 반복 작업에 시간을 쓴다.
- GUI 분석 도구는 결과는 보여주지만 **재현 가능한 코드**를 주지 않아서 다른 환경으로 옮기기 어렵다.

### 1.3 해결 방향
- **GUI로 실험하고, 코드로 가져간다.** 화면에서 고른 설정이 그대로 R·Python 코드가 된다.
- **실험 단위로 기록한다.** 실행할 때마다 설정·결과·코드·시각화가 하나의 "실험(Experiment)"으로 저장되어 비교할 수 있다.
- **헤르메스 페르소나.** 헤르메스가 데이터를 살펴보고, 알고리즘을 추천하고, 결과를 해석해 주는 동료 역할을 한다.

### 1.4 대상 사용자
| 사용자 | 니즈 |
|---|---|
| 데이터 분석 입문자 / 학생 | 코드 없이 모델을 돌려보고, 생성된 코드로 학습 |
| 현업 분석가 (마케팅, 기획 등) | CSV 하나로 빠른 예측·통계 검정 |
| 데이터 과학자 | 베이스라인 모델을 빠르게 만들고 코드로 이어서 작업 |
| 교육자 | 같은 데이터로 R과 Python 코드를 나란히 보여주는 교재 |

---

## 2. 핵심 개념

| 개념 | 설명 |
|---|---|
| **파트(Part)** | 모델의 대분류. 초기에는 `통계`, `머신러닝` 두 개. 이후 `딥러닝`, `시계열`, `군집/비지도` 등을 플러그인처럼 추가 |
| **알고리즘(Algorithm)** | 파트에 속한 개별 모델 (예: 선형회귀, 랜덤포레스트) |
| **하이퍼파라미터(Hyperparameter)** | 알고리즘별 조정값. 알고리즘을 고르면 제어판에 자동으로 나타남 |
| **데이터셋(Dataset)** | 업로드한 CSV 또는 예제 데이터 |
| **타겟(Target)** | 예측할 변수(종속변수). 피처(독립변수)는 나머지 중에서 고름 |
| **실험(Experiment)** | 데이터셋 + 타겟/피처 + 알고리즘 + 하이퍼파라미터 + 결과 + 코드 + 시각화를 묶은 실행 단위 |

---

## 3. 화면 구성 (UI)

### 3.1 전체 레이아웃

```
┌─────────────────────────────────────────────────────────────────────────┐
│  ⚚ HERMES  AI Data Scientist           [실험 기록] [설정]    [▶ 실행]   │
├──────────────────┬───────────────────────────┬──────────────────────────┤
│ ① 데이터 패널     │ ② 모델 패널                │ ④ 시각화 패널            │
│                  │                           │                          │
│ [CSV 업로드]     │ 파트: [통계] [머신러닝] [+] │  탭: 데이터 | 모델 | 진단 │
│ [예제 불러오기 ▼]│                           │                          │
│                  │ 알고리즘 목록              │   (차트 영역)            │
│ 미리보기 표      │  ○ 선형회귀                │                          │
│ 컬럼 정보/타입   │  ● 로지스틱 회귀           │                          │
│                  │  ○ ...                     │                          │
│ 타겟: [price ▼]  ├───────────────────────────┤                          │
│ 피처: ☑ ☑ ☐ ☑   │ ③ 하이퍼파라미터 제어판     │                          │
│                  │  penalty   [l2 ▼]          │                          │
│ 문제 유형: 회귀   │  C         ──●──── 1.0     │                          │
│ (자동 판별)      │  max_iter  [ 100 ]         │                          │
│                  │  [기본값으로] [헤르메스 추천]│                          │
├──────────────────┴───────────────────────────┴──────────────────────────┤
│ ⑤ 결과 & 코드 패널  탭: [결과 요약] [Python] [R] [헤르메스 해설] [📚 레퍼런스] [로그] │
│  정확도 0.87 | F1 0.84 | AUC 0.91          [복사] [.py 다운로드] [.R 다운] │
└─────────────────────────────────────────────────────────────────────────┘
```

### 3.2 패널별 상세

#### ① 데이터 패널
- **CSV 업로드**: 드래그앤드롭 / 파일 선택. 구분자(`,` `;` `\t`)·인코딩(UTF-8, CP949)·헤더 유무 자동 감지, 필요시 수동 지정
- **예제 불러오기**: 드롭다운으로 내장 예제 선택 (5장 참고)
- **미리보기**: 상위 100행 표, 행/열 수, 컬럼별 타입·결측치 수·고유값 수
- **타겟 선택**: 드롭다운. 고르면
  - 문제 유형 자동 판별: 수치형이고 고유값이 많으면 → 회귀 / 범주형 또는 고유값 적음 → 분류 (사용자가 바꿀 수 있음)
  - 해당 유형에 맞지 않는 알고리즘은 모델 패널에서 비활성화
- **피처 선택**: 체크박스 (기본값: 타겟 제외 전체, ID처럼 보이는 컬럼은 해제)
- **전처리 옵션 (기본 접힘)**: 결측치 처리, 범주형 인코딩, 스케일링, train/test 비율, 랜덤 시드

#### ② 모델 패널
- 상단 탭으로 **파트** 선택 (통계 / 머신러닝 / `+` 확장)
- 파트별 알고리즘 목록. 각 항목에 지원 문제 유형 배지(회귀/분류/검정)와 한 줄 설명 표시
- 알고리즘에 마우스를 올리면 간단한 설명·장단점 툴팁

#### ③ 하이퍼파라미터 제어판
- 알고리즘을 고르면 **알고리즘 정의(레지스트리)에서 자동 생성**됨 (7장)
- 입력 위젯: 슬라이더, 숫자 입력, 드롭다운, 토글, 다중 선택
- 파라미터마다 툴팁 설명, 기본값, 허용 범위 표시. 범위를 벗어나면 즉시 경고
- 버튼: `기본값으로`, `헤르메스 추천`(데이터 크기·특성 기반 추천값), `튜닝 모드`(그리드/랜덤 서치 범위 지정, 2단계)

#### ④ 시각화 패널
- 독립 패널. 크게 보기 / 새 창 분리 / PNG·SVG 내보내기 지원
- 탭 3개: **데이터 탐색**, **모델 결과**, **진단** (8장)
- 실행 전에도 데이터 탐색 시각화는 바로 볼 수 있음

#### ⑤ 결과 & 코드 패널
- **결과 요약**: 핵심 지표 카드, 계수표/변수 중요도 표
- **Python / R 탭**: 생성된 전체 소스코드. 문법 강조, 복사, 파일 다운로드, Jupyter(.ipynb)/R Markdown(.Rmd) 내보내기(2단계)
- **헤르메스 해설**: 결과를 자연어로 해석 (예: "타겟과 가장 관련이 큰 변수는 `sqft`이며…")
- **레퍼런스**: Kaggle·GitHub·논문에서 관련 자료를 찾고 헤르메스 인사이트를 보여줌 (10장)
- **로그**: 실행 로그, 경고, 에러 메시지

### 3.3 사용자 흐름

```
데이터 업로드/예제 선택
   → 미리보기 확인 → 타겟 선택 (문제 유형 자동 판별) → 피처 선택
   → 파트 선택 → 알고리즘 선택 → 하이퍼파라미터 조정
   → [▶ 실행]
   → 헤르메스가 실험 수행 (전처리 → 학습 → 평가 → 시각화 → 코드 생성)
   → 결과·시각화·R/Python 코드·해설 확인
   → 📚 레퍼런스 확인 (Kaggle·GitHub·논문) → 헤르메스 인사이트로 새 실험 만들기
   → 파라미터 수정 후 재실행 → 실험 기록에서 비교
```

---

## 4. 모델 파트와 알고리즘

### 4.1 통계 파트

| 알고리즘 | 문제 유형 | 주요 하이퍼파라미터 / 옵션 | Python | R |
|---|---|---|---|---|
| 선형회귀 (OLS) | 회귀 | 절편 포함, 상호작용항, 강건 표준오차(HC0~HC3) | statsmodels `OLS` | `lm()`, `sandwich` |
| 로지스틱 회귀 (GLM) | 이진 분류 | link(logit/probit), 절편, 임계값 | statsmodels `Logit`/`GLM` | `glm(family=binomial)` |
| 포아송 / 음이항 회귀 | 카운트 | link, offset 변수 | statsmodels `GLM` | `glm()`, `MASS::glm.nb` |
| 단계적 회귀 | 회귀 | 방향(forward/backward/both), 기준(AIC/BIC) | 자체 구현 | `step()` |
| t-검정 | 검정 | 단일/독립/대응, 등분산 가정, 유의수준, 대립가설 방향 | scipy.stats | `t.test()` |
| 분산분석 (ANOVA) | 검정 | one-way/two-way, 사후검정(Tukey) | statsmodels `anova_lm` | `aov()`, `TukeyHSD()` |
| 카이제곱 검정 | 검정 | 연속성 보정 | scipy.stats | `chisq.test()` |
| 상관분석 | 검정 | pearson/spearman/kendall | scipy.stats | `cor.test()` |

> 통계 파트는 **추론 중심**: 결과에 계수, 표준오차, p-value, 신뢰구간, R²/AIC 등을 보여준다.

### 4.2 머신러닝 파트

| 알고리즘 | 문제 유형 | 주요 하이퍼파라미터 | Python | R |
|---|---|---|---|---|
| Ridge / Lasso / ElasticNet | 회귀·분류 | alpha(λ), l1_ratio, max_iter | scikit-learn | `glmnet` |
| 의사결정나무 | 회귀·분류 | max_depth, min_samples_split, min_samples_leaf, criterion | scikit-learn | `rpart` |
| 랜덤포레스트 | 회귀·분류 | n_estimators, max_depth, max_features, min_samples_leaf, bootstrap | scikit-learn | `ranger` / `randomForest` |
| 그래디언트 부스팅 (XGBoost) | 회귀·분류 | n_estimators, learning_rate, max_depth, subsample, colsample_bytree, reg_lambda | `xgboost` | `xgboost` |
| LightGBM | 회귀·분류 | num_leaves, learning_rate, n_estimators, min_child_samples | `lightgbm` | `lightgbm` |
| SVM | 회귀·분류 | C, kernel, gamma, degree, epsilon(회귀) | scikit-learn | `e1071::svm` |
| K-최근접 이웃 (KNN) | 회귀·분류 | n_neighbors, weights, metric | scikit-learn | `kknn` / `caret` |
| 나이브 베이즈 | 분류 | var_smoothing / laplace | scikit-learn | `e1071::naiveBayes` |
| 다층 퍼셉트론 (MLP) | 회귀·분류 | hidden_layer_sizes, activation, alpha, learning_rate_init | scikit-learn | `nnet` |

> 머신러닝 파트는 **예측 중심**: 결과에 테스트 성능 지표, 교차검증 점수, 변수 중요도를 보여준다.

### 4.3 공통 평가 지표
- **회귀**: RMSE, MAE, R², MAPE
- **분류**: Accuracy, Precision, Recall, F1, ROC-AUC, Log Loss, 혼동행렬
- **검정**: 검정통계량, 자유도, p-value, 효과크기, 신뢰구간
- **공통 옵션**: Hold-out(기본 8:2) 또는 K-fold 교차검증(k 선택), 랜덤 시드 고정

### 4.4 확장 예정 파트 (로드맵)
- 비지도 학습: K-means, 계층적 군집, DBSCAN, PCA
- 시계열: ARIMA, Prophet, ETS
- 딥러닝: 표 데이터용 MLP/TabNet
- 생존분석: Kaplan-Meier, Cox 회귀

---

## 5. 데이터 파트

### 5.1 CSV 업로드
- 파일 열기: 드래그앤드롭 또는 Windows 파일 탐색기 대화상자. 원본은 그대로 두고 앱 데이터 폴더에 사본을 저장
- 권장 크기: 200MB 이하 (PC 메모리에 따라 경고. 사용 가능한 RAM의 1/4을 넘으면 샘플링 미리보기 + 경고)
- 자동 감지: 구분자, 인코딩(UTF-8 / CP949 / EUC-KR), 헤더, 날짜 컬럼
- 컬럼 타입 추론: 수치형 / 범주형 / 불리언 / 날짜 / 텍스트(ID)
- 검증: 빈 파일, 열 1개, 행 수 부족(< 20), 타겟 결측 비율 과다 → 헤르메스가 경고

### 5.2 내장 예제 데이터

| 예제 | 문제 유형 | 추천 타겟 | 용도 |
|---|---|---|---|
| Iris | 다중 분류 | `species` | 분류 입문 |
| Titanic | 이진 분류 | `survived` | 결측치·범주형 처리 |
| Boston/California Housing | 회귀 | `price` / `median_house_value` | 회귀 입문 |
| Wine Quality | 회귀·분류 | `quality` | 문제 유형 전환 예시 |
| Diabetes | 회귀 | `progression` | 통계 회귀 |
| mtcars | 회귀·검정 | `mpg` | R 사용자 친숙 / t-검정·ANOVA |
| Penguins | 다중 분류 | `species` | 결측치 있는 분류 |

- 예제를 고르면 **추천 타겟과 추천 알고리즘이 자동 선택**되어 바로 실행해 볼 수 있다.
- 예제 데이터는 라이선스가 확인된 공개 데이터만 쓰고, 출처를 화면에 표시한다.

### 5.3 타겟·피처 선택 규칙
- 타겟은 하나 (다중 타겟은 확장 과제)
- 검정 계열 알고리즘은 "타겟 + 그룹 변수" 형태로 입력 UI가 바뀐다 (예: t-검정은 수치형 타겟 1개 + 2수준 범주 변수 1개)
- 타겟과 거의 같은 피처(누수 의심, 상관 0.99 이상)는 헤르메스가 경고

---

## 6. 실행 엔진과 코드 생성

### 6.1 실행 파이프라인

```
[실행 클릭]
  1. 설정 검증      — 타겟/피처/알고리즘/파라미터 범위 확인
  2. 실험 스펙 생성  — 모든 설정을 하나의 JSON(ExperimentSpec)으로 직렬화
  3. 코드 생성      — ExperimentSpec → Python 코드, R 코드 (템플릿 렌더링)
  4. 실행           — 생성된 코드를 PC에 설치된 Python(헤르메스 전용 venv)/R의 격리된 자식 프로세스에서 실제로 실행 (11.6)
  5. 결과 수집      — 지표, 계수/중요도, 예측값, 시각화용 데이터를 JSON으로 반환
  6. 해설 생성      — LLM이 결과 JSON을 받아 헤르메스 해설 작성
  7. 실험 저장      — 실험 기록에 저장
```

**핵심 원칙: "보여주는 코드 = 실행된 코드".** 화면의 결과는 사용자에게 주는 코드를 실제로 돌려서 얻은 것이다. 그래서 사용자가 코드를 내려받아 자기 환경에서 돌리면 같은 결과(시드 고정)가 나온다.

### 6.2 코드 생성 방식
- **템플릿 기반 (기본)**: 알고리즘마다 Python/R 템플릿(Jinja2)을 둔다. 결정적이고 검증 가능하며 오류가 적다.
- **LLM 보조 (선택)**: 템플릿에 없는 요청(커스텀 전처리, 특수 시각화)은 LLM이 코드를 만들고, 실행에 성공한 경우에만 결과로 채택한다.
- 생성 코드 구조 (Python / R 공통):
  1. 라이브러리 로드
  2. 데이터 로드
  3. 전처리 (결측치, 인코딩, 스케일링)
  4. train/test 분할 (시드 고정)
  5. 모델 정의 (선택한 하이퍼파라미터 그대로)
  6. 학습
  7. 평가
  8. 시각화
- 코드에는 단계별 한국어 주석을 단다 (설정에서 영어로 바꿀 수 있음).

### 6.3 생성 코드 예시 (랜덤포레스트 분류, Python)

```python
# === Hermes Experiment #12 : RandomForest / Titanic / target=survived ===
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# 1. 데이터 로드
df = pd.read_csv("titanic.csv")
X = df[["pclass", "sex", "age", "fare"]]
y = df["survived"]

# 2. 전처리
X = pd.get_dummies(X, drop_first=True)
X["age"] = X["age"].fillna(X["age"].median())

# 3. 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4. 모델 정의 및 학습
model = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)
model.fit(X_train, y_train)

# 5. 평가
pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]
print("Accuracy:", accuracy_score(y_test, pred))
print("F1      :", f1_score(y_test, pred))
print("ROC-AUC :", roc_auc_score(y_test, proba))
```

같은 실험의 R 코드는 `ranger::ranger(num.trees = 300, max.depth = 6, seed = 42)` 등으로 대응시켜 생성한다.

### 6.4 R / Python 결과 차이 처리
- 같은 알고리즘이라도 구현체가 달라서 결과가 조금씩 다를 수 있다 (예: sklearn RF와 ranger).
- 기본 실행 언어(설정)는 **Python**. R 코드는 대응 코드로 생성하고, 사용자가 원하면 R로도 실행해서 결과를 나란히 비교할 수 있다.
- 하이퍼파라미터 이름이 다르면 레지스트리에 매핑을 정의한다 (`n_estimators` ↔ `num.trees`). 대응하는 것이 없는 파라미터는 코드 주석으로 알린다.

---

## 7. 알고리즘 레지스트리 (확장성 설계)

파트·알고리즘·하이퍼파라미터를 **코드가 아니라 선언형 정의 파일**로 관리한다. 새 알고리즘이나 파트를 추가할 때 UI 코드를 고치지 않아도 된다.

```yaml
# registry/ml/random_forest.yaml
id: random_forest
part: machine_learning
name: { ko: 랜덤포레스트, en: Random Forest }
tasks: [regression, classification]
description: 여러 결정트리를 앙상블해 과적합을 줄이는 모델
hyperparameters:
  - key: n_estimators
    label: 트리 개수
    type: int
    widget: slider
    default: 100
    min: 10
    max: 1000
    step: 10
    help: 트리가 많을수록 안정적이지만 학습이 느려집니다.
    map: { python: n_estimators, r: num.trees }
  - key: max_depth
    label: 최대 깊이
    type: int
    nullable: true          # null = 제한 없음
    widget: number
    default: null
    min: 1
    max: 50
    map: { python: max_depth, r: max.depth }
  - key: max_features
    label: 분할 시 고려할 피처 수
    type: enum
    options: [sqrt, log2, all]
    default: sqrt
    map: { python: max_features, r: mtry }
templates:
  python: templates/python/random_forest.py.j2
  r: templates/r/random_forest.R.j2
outputs: [metrics, feature_importance, predictions]
visualizations: [feature_importance, confusion_matrix, roc_curve, residual_plot]
references:                 # 레퍼런스 패널의 '알고리즘 원전'으로 항상 표시
  - { type: paper, title: "Random Forests", authors: "L. Breiman", year: 2001, doi: "10.1023/A:1010933404324" }
  - { type: doc, title: "scikit-learn RandomForestClassifier", url: "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html" }
  - { type: doc, title: "ranger (R)", url: "https://cran.r-project.org/package=ranger" }
```

- **파트 추가** = `registry/<part>/` 폴더와 파트 메타파일 추가
- **알고리즘 추가** = YAML 1개 + Python 템플릿 + R 템플릿
- 파라미터 간 조건부 표시도 지원 (예: SVM `kernel=poly`일 때만 `degree` 표시 → `show_if: { kernel: poly }`)

---

## 8. 시각화 패널

### 8.1 데이터 탐색 (실행 전에도 사용 가능)
- 변수 분포: 히스토그램, 박스플롯, 막대그래프(범주형)
- 결측치 맵
- 상관 히트맵
- 산점도 행렬 / 타겟 대비 산점도
- 타겟 분포 (클래스 불균형 확인)

### 8.2 모델 결과
| 문제 유형 | 시각화 |
|---|---|
| 회귀 | 실제값 vs 예측값 산점도, 잔차 플롯, 잔차 히스토그램, Q-Q 플롯 |
| 분류 | 혼동행렬, ROC 곡선, PR 곡선, 확률 분포, Calibration 곡선 |
| 통계 모델 | 계수 + 신뢰구간 Forest plot, 회귀 진단 4종(Residuals vs Fitted 등) |
| 트리 계열 | 변수 중요도, 의사결정나무 구조도, SHAP 요약(2단계) |
| 검정 | 그룹별 박스플롯/평균 비교, 검정통계량 분포와 기각역 |

### 8.3 진단 / 비교
- 학습 곡선, 검증 곡선 (하이퍼파라미터 vs 성능)
- **실험 비교**: 여러 실험의 지표를 나란히 막대/레이더 차트로 비교
- 교차검증 fold별 점수 분포

### 8.4 구현 방침
- 화면 차트는 **인터랙티브 웹 차트**(Plotly 또는 ECharts). 백엔드는 차트용 **데이터만 JSON으로** 넘기고 프론트에서 그린다.
- 생성 코드 안에는 각 언어의 표준 시각화 코드(Python: matplotlib/seaborn, R: ggplot2)를 넣어서 사용자가 자기 환경에서 같은 그림을 그릴 수 있게 한다.
- 색상·테마를 통일하고 라이트/다크 모드를 지원한다.

---

## 9. 헤르메스 (AI 페르소나)

### 9.1 캐릭터
- 이름: **헤르메스** — 그리스 신화에서 신들의 전령이자 지식을 전하는 존재. "데이터의 의미를 사람에게 전하는 전령"이라는 뜻을 담는다.
- 성격: 침착하고 호기심이 많은 실험가. 근거와 함께 말하고, 확신이 없으면 그렇다고 말한다.
- 상징: 날개 달린 지팡이(케리케이온) 모티프 아이콘, 실험 중일 때 애니메이션

### 9.2 헤르메스가 하는 일

| 단계 | 헤르메스 기능 |
|---|---|
| 데이터 로드 시 | 데이터 요약 ("891행 12열, `age` 결측 19.9%"), 문제점 경고, 추천 타겟 제시 |
| 알고리즘 선택 시 | 데이터 크기·유형에 맞는 알고리즘 추천과 이유 |
| 파라미터 조정 시 | `헤르메스 추천`값 제시, 위험한 설정 경고 (예: max_depth 무제한 + 작은 데이터 → 과적합) |
| 실행 중 | 진행 단계 실시간 표시 ("전처리 중… 학습 중… 평가 중…") |
| 실행 후 | 결과 해설, 다음 실험 제안 ("max_depth를 4로 낮추면 과적합이 줄 수 있습니다") |
| 대화 | 우측 채팅으로 질문 ("왜 sex 변수가 중요해?", "Lasso로도 해봐") → 설정 변경·실행까지 수행 |

### 9.3 자율 실험 모드 (2단계)
- 사용자가 목표만 정하면 ("AUC 최대화, 10회 이내") 헤르메스가 알고리즘과 하이퍼파라미터를 바꿔가며 여러 실험을 직접 돌리고, 리더보드와 최종 추천 모델을 보고한다.
- 각 시도는 모두 일반 실험으로 기록되어 사용자가 확인·재현할 수 있다.

### 9.4 LLM 사용 원칙
- 수치 결과는 **항상 실행 엔진이 계산한 값**만 쓴다. LLM은 해석·추천·대화만 맡는다.
- LLM에는 원본 데이터 전체가 아니라 **스키마·요약 통계·결과 JSON**만 보낸다 (개인정보 보호, 비용 절감).
- LLM 기능을 꺼도 핵심 기능(업로드→실행→코드→시각화)은 모두 동작해야 한다.

### 9.5 LLM 연결 방식: 설치된 Claude Code 사용 (D5)
헤르메스의 대화·해설은 **API 키 대신 사용자 PC에 설치·로그인된 Claude Code CLI**를 호출해 처리한다. 사용자의 Claude 구독을 그대로 쓰므로 별도 키 발급·과금 설정이 필요 없다.

```
헤르메스 화면 (대화 탭) ──질문──▶ 엔진 POST /api/assistant/chat
   ▲                                   │ 컨텍스트 조립: 데이터 요약 + 현재 설정 + 실험 결과 JSON + 실험 기록
   │  답변 실시간 표시 (NDJSON 스트림)    ▼
   └──────────────────────────── claude -p --output-format stream-json [--resume 세션ID]
                                        --system-prompt "헤르메스 페르소나·규칙"
                                        --tools WebSearch,WebFetch --strict-mcp-config
```

| 항목 | 설계 |
|---|---|
| 호출 | 엔진이 `claude -p`를 자식 프로세스로 실행. 질문은 stdin으로 전달(한글·긴 문맥 안전), 답변은 `stream-json`으로 받아 화면에 실시간 표시 |
| 대화 이어가기 | 첫 응답의 `session_id`를 보관하고 다음 질문부터 `--resume`. 데이터셋을 바꾸면 새 대화 |
| 보내는 정보 | 열 이름·유형·결측·요약 통계, 현재 알고리즘·하이퍼파라미터(허용 범위 포함), 실험 결과 지표·변수 중요도·계수, 이 데이터의 실험 기록. **원본 행은 보내지 않음** |
| 도구 제한 | 파일 수정·명령 실행 도구는 끄고 **WebSearch·WebFetch만 허용** → 레퍼런스(Kaggle·GitHub·논문) 검색을 별도 API 키 없이 처리. MCP 서버·플러그인 훅은 로드하지 않음 |
| 설정 변경 제안 | 헤르메스가 답변 끝에 `hermes-actions` JSON 블록으로 변경안(알고리즘·하이퍼파라미터·피처)을 내면, 엔진이 레지스트리로 검증한 것만 **[적용]** 버튼으로 표시. 실행은 사용자가 직접 |
| 수치 신뢰 | 시스템 프롬프트로 "컨텍스트에 있는 숫자만 인용, 없으면 모른다고 답함"을 강제 |
| 대체 동작 | Claude Code 미설치·미로그인이면 대화 탭에 로그인 안내를 띄우고 규칙 기반 해설은 그대로 동작 |
| 모델 | 기본 `sonnet` (환경 변수 `HERMES_CLAUDE_MODEL`로 변경) |
| 사용 범위 | 본인 PC·본인 구독으로 쓰는 개인 사용 기준. 배포 시에는 각 사용자가 자기 Claude Code에 로그인해 쓰는 구조이며, 원하는 사용자를 위해 API 키 방식을 선택지로 추가한다 |

~~후속: 헤르메스 엔진을 MCP 서버로 노출해 Claude Code 대화창에서 실험 실행~~ → **보류 (2026-12-03)**: 효용 대비 우선순위 낮음. 필요 시 엔진 REST API를 그대로 감싸면 된다.

---

## 10. 레퍼런스 (Kaggle · GitHub · 논문)

> "헤르메스는 혼자 실험하지 않는다. 다른 사람이 같은 문제를 어떻게 풀었는지 먼저 찾아본다."

### 10.1 목적
- 지금 다루는 데이터·타겟·알고리즘과 **비슷한 문제를 다른 사람들이 어떻게 풀었는지** 찾아 보여준다.
- 찾은 자료에서 **실험에 바로 써먹을 통찰**(유효했던 피처 엔지니어링, 잘 맞는 알고리즘, 하이퍼파라미터 범위, 보통 나오는 성능 수준)을 뽑아 다음 실험 설정으로 제안한다.
- 모든 통찰에는 **출처 링크를 붙인다.** 출처가 없는 주장은 통찰로 표시하지 않는다.

### 10.2 검색 소스

| 소스 | 찾는 것 | 연동 방식 | 비고 |
|---|---|---|---|
| **Kaggle** | 비슷한 데이터셋, 관련 대회, 상위 노트북(Code) | Kaggle 공식 API (`datasets list`, `competitions list`, `kernels list`) | 사용자 Kaggle API 토큰 필요. 메타데이터·링크 중심 |
| **GitHub** | 같은 알고리즘·도메인을 구현한 저장소, 예제 코드 | GitHub REST Search API (repositories, code) | 토큰이 있으면 호출 한도 상향. 스타 수·최근 업데이트로 정렬 |
| **논문** | 알고리즘 원 논문, 해당 도메인 적용 사례, 벤치마크 | arXiv API, Semantic Scholar API, OpenAlex | 초록·인용 수·연도 제공. 오픈 액세스면 PDF 링크 |
| **알고리즘 원전 (내장)** | 각 알고리즘의 대표 논문·공식 문서 | 레지스트리 YAML의 `references:` 필드 | 외부 검색 없이 항상 표시 |

> 소스는 레지스트리처럼 **커넥터 플러그인**으로 만들어, 이후 Hugging Face, OpenML, Papers 리포지토리, 사내 위키 등을 같은 인터페이스로 추가한다.

### 10.3 검색 쿼리 자동 생성
사용자가 검색어를 직접 입력할 수도 있지만, 기본은 **현재 실험 맥락으로 헤르메스가 쿼리를 만드는 것**이다.

| 맥락 | 예시 |
|---|---|
| 데이터 도메인 (컬럼명·파일명으로 추론) | `titanic`, `survival`, `passenger` |
| 타겟과 문제 유형 | `binary classification survived` |
| 선택한 알고리즘 | `random forest`, `xgboost tuning` |
| 데이터 특성 | `imbalanced`, `missing values`, `small tabular dataset` |

- 생성된 쿼리는 검색 전에 화면에 보여주고 사용자가 고칠 수 있다.
- **외부로 나가는 것은 쿼리 키워드뿐**이다. 데이터 값, 파일 내용은 절대 외부 검색에 쓰지 않는다.

### 10.4 화면 (레퍼런스 패널)

```
┌─ 📚 레퍼런스 ─────────────────────────────────────────────────────────┐
│ 검색어: [titanic binary classification random forest     ] [🔍 검색]  │
│ 소스:  ☑ Kaggle  ☑ GitHub  ☑ 논문        정렬: [관련도 ▼]             │
├───────────────────────────────────────────────────────────────────────┤
│ 💡 헤르메스 인사이트 (출처 6건 종합)                                    │
│  1. 상위 노트북 다수가 Name에서 호칭(Mr/Mrs/Miss)을 뽑아 피처로 사용 [K1][K3]│
│  2. 이 데이터에서 트리 앙상블 정확도는 대체로 0.80~0.84 [K1][K2]          │
│  3. max_depth 4~8 구간이 많이 쓰임 [K3][G1]                              │
│                       [이 제안으로 새 실험 만들기]  [근거 보기]          │
├───────────────────────────────────────────────────────────────────────┤
│ [Kaggle]  Titanic - ML from Disaster (대회)   ★ 참가 15,000+   [열기]   │
│ [Kaggle]  Titanic Top 4% with ensemble (노트북) ▲ 2.1k        [열기]    │
│ [GitHub]  user/titanic-ml  ★ 1.2k  Python  업데이트 2026-08    [열기]   │
│ [논문]    Random Forests — Breiman (2001)  인용 100k+          [열기]   │
│                                                [📌 실험에 저장]          │
└───────────────────────────────────────────────────────────────────────┘
```

- 위치: 결과 & 코드 패널의 `레퍼런스` 탭 + 우측 드로어(실험 중 언제든 열 수 있음)
- 결과 카드: 소스 배지, 제목, 요약 1~2줄, 신뢰 신호(스타·추천 수·인용 수·연도), 원문 링크
- `📌 실험에 저장`: 참고한 자료를 실험에 묶어 두고, 보고서·코드 주석에 출처로 남긴다.

### 10.5 헤르메스 인사이트 → 실험 연결
레퍼런스가 "읽을거리"로 끝나지 않고 **다음 실험으로 이어지는 것**이 핵심이다.

```
레퍼런스 검색 → 결과 수집(메타데이터·초록·README·노트북 설명)
  → 헤르메스가 통찰 추출 (피처 아이디어 / 알고리즘 / 파라미터 범위 / 성능 수준)
  → 각 통찰을 ExperimentSpec 변경안으로 변환
  → 사용자 확인 → [새 실험 만들기] → 실행 → 결과를 레퍼런스 수치와 비교
```

| 통찰 종류 | 실험에 반영되는 방식 |
|---|---|
| 알고리즘 추천 | 모델 패널에서 해당 알고리즘 선택 |
| 하이퍼파라미터 범위 | 제어판 값 설정 또는 튜닝 모드 탐색 범위로 지정 |
| 피처 엔지니어링 아이디어 | 전처리 단계 제안 (예: 파생변수 생성) → 생성 코드에 주석과 함께 반영 |
| 성능 수준 (벤치마크) | 결과 화면에 "참고 범위" 띠로 표시 → 내 결과와 비교 |
| 평가 방법 | 대회 평가 지표가 다르면 해당 지표 추가 제안 |

- 헤르메스는 변경안만 제시하고, **적용은 항상 사용자가 확인**한 뒤에 한다.
- 벤치마크 비교에는 "데이터 분할·전처리가 달라 직접 비교는 참고용"이라는 안내를 함께 표시한다.

### 10.6 레퍼런스 활용 지점 (자동 제안)
- **데이터 로드 직후**: "비슷한 Kaggle 데이터셋/대회가 있습니다" 알림
- **알고리즘 선택 시**: 알고리즘 원 논문과 공식 문서, 대표 구현 저장소
- **결과가 기대보다 낮을 때**: "같은 데이터에서 다른 사람들은 0.83 정도를 냈습니다. 차이가 나는 이유 후보: …"
- **자율 실험 모드**: 레퍼런스에서 뽑은 아이디어를 실험 후보 목록에 넣어 차례로 시도
- **보고서 내보내기**: 참고문헌 목록(BibTeX / APA)을 자동으로 붙임

### 10.7 운영 원칙
- **저작권·라이선스**: 외부 콘텐츠는 메타데이터, 짧은 요약, 링크만 저장한다. 노트북·코드 원문을 그대로 복제해 생성 코드에 넣지 않는다. GitHub 코드를 참고할 때는 저장소 라이선스를 표시한다.
- **호출 한도·비용**: 검색 결과를 쿼리별로 로컬 SQLite에 캐싱(기본 24시간), 소스별 rate limit 관리. API 토큰은 사용자가 각자 등록하고 Windows 자격 증명 관리자에 저장.
- **신뢰도**: 결과마다 신뢰 신호(스타, 추천, 인용 수, 최신성)를 보여주고, 헤르메스 인사이트에는 근거 출처 번호를 반드시 단다.
- **오프라인/비활성화**: 레퍼런스 기능을 꺼도 나머지 기능은 그대로 동작한다. 사내 망 등 외부 접속이 막힌 환경에서는 내장 알고리즘 원전만 보여준다.

---

## 11. 시스템 아키텍처

### 11.0 배포 형태 결정: Windows PC 설치형

**결정 (2026-12-02)**: 헤르메스는 **Windows PC에 설치해서 쓰는 데스크톱 앱**으로 만든다.

| 이유 | 설명 |
|---|---|
| 데이터 보안 | 사용자 데이터가 PC 밖으로 나가지 않음. 외부로는 레퍼런스 검색 키워드와 LLM용 요약만 전송 |
| 실행 보안·비용 | 사용자 자신의 PC에서 자기 코드를 실행하므로 여러 사용자를 격리하는 서버 인프라와 서버 비용이 필요 없음 |
| 코드 활용 | 생성된 R/Python 코드를 같은 PC에서 바로 열어 이어서 작업 |
| API 키 | Kaggle·GitHub·Claude 키를 사용자가 직접 등록 (16장 7번 해결) |

**설계 원칙: "웹 기술로 만든 데스크톱 앱"**. 화면은 웹 기술(React), 엔진은 로컬 HTTP 서버(FastAPI)로 만들고 데스크톱 셸이 둘을 묶는다. 나중에 웹 서비스로 확장하더라도 화면과 엔진은 그대로 쓰고 **실행기(Runner)와 저장소만 교체**하면 되도록 인터페이스를 분리한다.

### 11.1 구성도

```
┌─────────────────────── Hermes.exe (Tauri 2 데스크톱 셸) ───────────────────────────┐
│                                                                                    │
│  ┌──────────────── UI (React + TypeScript, WebView2) ────────────────────────────┐ │
│  │ 데이터 | 모델 | 하이퍼파라미터 제어판 | 시각화(Plotly) | 코드(Monaco) | 레퍼런스 | 채팅 │ │
│  └──────────────────────────────┬────────────────────────────────────────────────┘ │
│                                 │ http://127.0.0.1:{임의 포트}  + 실행마다 발급한 토큰 │
│                                 │ REST + SSE(진행 상황)                              │
│  ┌──────────────────────────────▼──── 헤르메스 엔진 (FastAPI, 사이드카 프로세스) ──┐ │
│  │ 데이터셋 | 레지스트리 | 코드 생성기(Jinja2) | 실험 관리 | 헤르메스 에이전트       │ │
│  │ 레퍼런스 서비스(커넥터) | 작업 관리자(프로세스 풀, 취소·타임아웃)                 │ │
│  └───────┬───────────────────────┬─────────────────────────┬─────────────┬────────┘ │
│          │ 자식 프로세스          │ 자식 프로세스            │             │          │
│  ┌───────▼──────────┐   ┌────────▼─────────┐               │             │          │
│  │ Python 실행기     │   │ R 실행기          │               │             │          │
│  │ (설치된 Python +  │   │ (설치된 R 4.x,   │               │             │          │
│  │  전용 venv)       │   │  Rscript.exe)    │               │             │          │
│  └───────┬──────────┘   └────────┬─────────┘               │             │          │
│          └──────────┬────────────┘                         │             │          │
│   ┌─────────────────▼──────────────────────────────┐       │             │          │
│   │ 로컬 저장소 (%LOCALAPPDATA%\Hermes 또는 지정 경로)│       │             │          │
│   │  hermes.db (SQLite) | datasets\ | experiments\  │       │             │          │
│   │  cache\ | logs\                                 │       │             │          │
│   └────────────────────────────────────────────────┘       │             │          │
└────────────────────────────────────────────────────────────┼─────────────┼──────────┘
                                          인터넷 (선택, 꺼도 핵심 기능 동작) │             │
                                                   ┌────────▼───────┐ ┌───▼──────────────┐
                                                   │ Claude API     │ │ Kaggle·GitHub·논문 │
                                                   │ (사용자 키)     │ │ API (사용자 키)    │
                                                   └────────────────┘ └──────────────────┘
```

### 11.2 기술 스택

| 영역 | 선택 | 이유 |
|---|---|---|
| 데스크톱 셸 | **Tauri 2** (Rust) | Electron보다 설치 파일·메모리가 작음. Windows에 기본 포함된 WebView2 사용. 사이드카 프로세스 관리, 자동 업데이트, NSIS/MSI 설치 파일 생성 기능 내장 |
| UI | React + Vite + TypeScript, Tailwind, shadcn/ui | 정적 빌드로 앱에 포함 (서버 렌더링 불필요). 웹 서비스 확장 시 그대로 재사용 |
| 차트 | Plotly.js (또는 ECharts) | 통계 차트 종류가 많고 인터랙티브 |
| 코드 뷰어 | Monaco Editor | 문법 강조, 사용자가 수정 후 재실행(3단계) |
| 엔진 | FastAPI + Uvicorn (127.0.0.1 전용) | Python 데이터 생태계와 같은 언어 |
| Python | **PC에 설치된 Python (3.10+)** 을 찾아서 헤르메스 전용 가상환경 생성 (**uv**로 패키지 버전 고정) | 설치 파일이 작고, 사용자가 쓰는 환경과 같아서 생성 코드를 바로 이어 쓸 수 있음. 기존 환경은 건드리지 않음 |
| R | **PC에 설치된 R (4.2+)** 을 레지스트리로 찾아 `Rscript.exe`로 실행. 패키지는 헤르메스 전용 라이브러리에 CRAN 바이너리로 설치 | 컴파일 없이 설치. 사용자 기존 라이브러리와 충돌 없음 |
| 작업 관리 | 엔진 내부 프로세스 풀 (asyncio + 자식 프로세스) | Redis 같은 별도 서버 불필요 |
| DB | **SQLite** | 설치·관리 불필요한 단일 파일 DB |
| 파일 저장 | 로컬 폴더 | 데이터셋 사본, 실험 결과물, 생성 코드, 차트 이미지 |
| 비밀 저장 | Windows 자격 증명 관리자 (Python `keyring`) | API 키를 평문 파일에 저장하지 않음 |
| LLM | Claude API (사용자 키) | 헤르메스 해설·추천·대화·레퍼런스 인사이트 추출 |
| 레퍼런스 | Kaggle API, GitHub REST API, arXiv API, Semantic Scholar API, OpenAlex | 공식 API 기반 검색 (스크래핑 없음) |
| 캐시 | SQLite 테이블 | 레퍼런스 검색 결과 캐싱, rate limit 기록 |
| 설치 파일 | Tauri 번들러 → NSIS 설치 파일(.exe) + MSI(기업 배포용) | 일반 사용자는 exe, 기업 IT는 MSI로 일괄 배포 |
| 업데이트 | Tauri Updater (서명된 업데이트 매니페스트) | 앱만 업데이트. 패키지 목록이 바뀌면 전용 환경에 차이만 설치 |

### 11.3 실행 결과 표준 포맷 (실행기 → API)
Python과 R 실행기는 모두 같은 형식의 `result.json`을 출력해서 프론트가 언어와 상관없이 같은 방식으로 그린다.

```json
{
  "experiment_id": "exp_012",
  "status": "success",
  "task": "classification",
  "metrics": { "accuracy": 0.87, "f1": 0.84, "roc_auc": 0.91 },
  "cv_scores": [0.85, 0.88, 0.86, 0.89, 0.87],
  "coefficients": null,
  "feature_importance": [{ "feature": "sex_male", "value": 0.31 }],
  "plots": {
    "confusion_matrix": { "labels": [0, 1], "matrix": [[98, 12], [11, 58]] },
    "roc_curve": { "fpr": [], "tpr": [], "auc": 0.91 }
  },
  "warnings": [],
  "runtime_sec": 2.4
}
```

### 11.4 주요 API

| Method | Endpoint | 설명 |
|---|---|---|
| POST | `/datasets` | CSV 업로드 |
| GET | `/datasets/examples` | 예제 목록 |
| POST | `/datasets/examples/{id}` | 예제 불러오기 |
| GET | `/datasets/{id}/profile` | 컬럼 타입·요약 통계·결측치 |
| GET | `/registry/parts` | 파트 목록 |
| GET | `/registry/parts/{part}/algorithms` | 알고리즘 + 하이퍼파라미터 스키마 |
| POST | `/experiments` | 실험 생성·실행 (ExperimentSpec) |
| GET | `/experiments/{id}/stream` | 실행 진행 상황 (SSE) |
| GET | `/experiments/{id}` | 결과 + 코드 + 시각화 데이터 |
| GET | `/experiments/{id}/code?lang=python\|r` | 소스코드 다운로드 |
| GET | `/experiments?dataset_id=` | 실험 기록 / 비교 |
| POST | `/hermes/chat` | 헤르메스 대화 |
| GET | `/references/query?experiment_id=` | 실험 맥락으로 만든 추천 검색어 |
| POST | `/references/search` | 레퍼런스 검색 (query, sources[], sort) |
| POST | `/references/insights` | 검색 결과 → 헤르메스 인사이트 + ExperimentSpec 변경안 |
| POST | `/experiments/{id}/references` | 레퍼런스를 실험에 저장 |
| GET | `/experiments/{id}/references?format=bibtex\|apa` | 참고문헌 내보내기 |

### 11.5 핵심 데이터 모델

```
Dataset     (id, name, source[upload|example], file_path, n_rows, n_cols, schema_json, created_at)
Experiment  (id, dataset_id, part, algorithm_id, task, target, features[],
             hyperparams_json, preprocessing_json, split_json, seed,
             exec_language, status, result_json, code_python, code_r,
             hermes_summary, runtime_sec, created_at)
Reference   (id, source[kaggle|github|arxiv|semantic_scholar|openalex|builtin],
             type[dataset|competition|notebook|repo|paper], title, url, authors,
             year, summary, signals_json(stars/votes/citations), license, fetched_at)
ExperimentReference (experiment_id, reference_id, note, used_in_insight)
ReferenceInsight    (id, experiment_id, kind[algorithm|hyperparam|feature|benchmark|metric],
                     text, spec_patch_json, reference_ids[], applied)
Settings    (key, value)   -- 언어, 테마, 데이터 폴더 경로, 기본 실행 언어, 외부 연결 허용 여부 등
```

### 11.6 Windows 설치·실행 설계

#### 시스템 요구사항
| 항목 | 최소 | 권장 |
|---|---|---|
| OS | Windows 10 22H2 64비트 | Windows 11 64비트 |
| CPU | x64 4코어 | x64 8코어 이상 |
| RAM | 8GB | 16GB 이상 |
| Python | 3.10 이상 설치 (필수) | 3.12 |
| R | 4.2 이상 설치 (R 실행 시) | 4.5 |
| 디스크 | 앱 100MB + 전용 Python 환경 약 1.5GB + R 패키지 약 300MB | 10GB 이상 (데이터·실험 기록) |
| 기타 | WebView2 런타임 (Windows 11 기본 포함, 10은 설치 파일이 자동 설치) | 인터넷 (LLM·레퍼런스 사용 시) |

> ARM64 Windows(Snapdragon 노트북)는 2단계에서 지원 검토. x64 에뮬레이션으로는 우선 동작.

#### 런타임 전략: PC에 설치된 R·Python 사용 (D4)
헤르메스는 R·Python을 **내장하지 않고**, 사용자 PC에 이미 설치된 R·Python을 찾아서 쓴다. 대상 사용자는 R/Python을 이미 쓰는 분석가·학생이고, 생성 코드를 자기 환경에서 그대로 이어서 쓰는 것이 핵심 가치이기 때문이다.

```
Hermes-Setup-1.0.0.exe  (예상 20~40MB)
 ├─ 헤르메스 앱 (UI + 엔진 소스)
 └─ 예제 데이터
```

**첫 실행 시 "환경 점검 마법사"**
```
1. Python 찾기  — PATH, py 런처(py -0p), Anaconda/Miniconda, 레지스트리(HKLM/HKCU\Software\Python)
                 여러 개면 목록으로 보여주고 선택 (3.10 이상)
2. R 찾기       — 레지스트리(HKLM/HKCU\Software\R-core\R), C:\Program Files\R\R-*, PATH
                 R은 보통 PATH에 없으므로 레지스트리 탐색이 기본
3. 헤르메스 전용 Python 환경 생성
               — 선택한 Python으로 %LOCALAPPDATA%\Hermes\venv 생성 (uv 사용)
               — 엔진·실험 패키지를 버전 고정 목록(uv.lock)대로 설치
               — 사용자의 기존 Python·Anaconda 환경은 건드리지 않음
4. R 패키지 점검 — 필요한 패키지 중 없는 것을 목록으로 보여주고 동의 후 설치
               — 헤르메스 전용 라이브러리(%LOCALAPPDATA%\Hermes\Rlib)에 CRAN Windows 바이너리로 설치
               — 사용자의 기존 R 라이브러리는 건드리지 않음
5. 점검 결과    — Python ✅ / R ✅ / 누락 패키지 / 인터넷 연결 / API 키 등록 여부
```

- **R이 없으면**: R 코드 생성은 그대로 되고 "R로 실행"만 비활성화. CRAN 다운로드 페이지 링크와 설치 후 [다시 찾기] 버튼 제공
- **Python이 없으면**: 엔진이 Python으로 동작하므로 필수. python.org 설치 안내 또는 `winget install Python.Python.3.12` 실행 버튼 제공
- 설정 화면에서 언제든 다른 Python/R 버전으로 바꿀 수 있고, 전용 환경을 **재설치/초기화**할 수 있다.
- 생성 코드에는 필요한 패키지 설치 명령(`pip install ...`, `install.packages(...)`)을 주석으로 함께 넣어, 헤르메스 밖에서 실행할 때도 바로 쓸 수 있게 한다.
- (향후) R/Python이 없는 일반 사용자 대상 배포가 필요해지면 **런타임 내장 설치판**을 별도로 만든다.

**필요 패키지 목록 (초기)**

| 언어 | 패키지 |
|---|---|
| Python (엔진) | fastapi, uvicorn, jinja2, pydantic, keyring, httpx |
| Python (실험) | pandas, numpy, scipy, scikit-learn, statsmodels, xgboost, lightgbm, matplotlib, seaborn |
| R (실험) | jsonlite, broom, ranger, glmnet, xgboost, e1071, rpart, MASS, sandwich, nnet, kknn, ggplot2 |

#### 설치 경로와 한글 경로 문제
- 기본 프로그램 경로: `C:\Program Files\Hermes\` (관리자 권한 설치) 또는 `%LOCALAPPDATA%\Programs\Hermes\` (관리자 권한 없이 사용자별 설치)
- 데이터 폴더 기본값: `%LOCALAPPDATA%\Hermes\`, 설정에서 변경 가능 (예: `D:\HermesData`)
- **한글·공백 경로 대응**: Windows 사용자 이름이 한글이면 `C:\Users\홍길동\...`처럼 경로에 한글이 들어가 R과 일부 Python 패키지가 오작동할 수 있다.
  - 설치 프로그램이 경로에 ASCII가 아닌 문자가 있는지 검사하고, 있으면 `C:\Hermes\` 같은 영문 경로를 제안
  - 실행기에 넘기는 작업 폴더는 항상 영문 경로로 만들고, 사용자 파일은 작업 폴더로 복사해서 사용
  - 엔진·실행기 모두 UTF-8 모드로 실행 (`PYTHONUTF8=1`, R은 UTF-8 로케일 지정)

#### 엔진 시작과 로컬 보안
- 앱을 켜면 Tauri가 엔진(헤르메스 전용 venv의 Python)을 사이드카로 실행 → 엔진은 `127.0.0.1`의 임의 포트에서만 대기
- 앱 실행마다 무작위 토큰을 발급해 UI 요청에만 붙인다. 같은 PC의 다른 프로그램이나 웹사이트가 엔진을 호출하지 못하게 한다 (CORS 차단, Host 헤더 검사).
- 앱을 닫으면 엔진과 모든 실행 중인 자식 프로세스를 함께 종료한다 (Job Object로 묶어서 남는 프로세스가 없게 함).
- 첫 실행 목표 시간: 앱 아이콘 클릭 → 화면 표시 5초 이내

#### 코드 실행 격리 (로컬)
| 위협 | 대응 |
|---|---|
| 무한 루프·메모리 폭주로 PC가 멈춤 | 실험마다 자식 프로세스 + **Windows Job Object**로 메모리 상한(기본: 전체 RAM의 50%)·CPU 우선순위 낮춤·제한 시간(기본 10분) 설정. [중지] 버튼으로 즉시 종료 |
| 템플릿 코드 | 검증된 템플릿만 쓰므로 파일 삭제·네트워크 접근 코드가 없음 |
| LLM이 만든 코드 | 실행 전 정적 검사로 위험 호출(파일 삭제, `subprocess`, 소켓·HTTP, `system()`/`shell()` 등)을 차단하고, 코드를 사용자에게 보여주고 **승인을 받은 뒤** 실행 |
| 파일 접근 범위 | 실행기 작업 폴더를 실험별 폴더로 지정하고 그 밖의 경로는 쓰지 않도록 템플릿 설계 |

#### 업데이트
- 앱을 시작할 때 업데이트를 확인 → 사용자 동의 후 백그라운드 다운로드 → 다음 실행 시 적용
- 패키지 목록(uv.lock, R 패키지 목록)이 바뀌면 업데이트 후 첫 실행 때 전용 환경에 차이만 설치한다. 기존 실험의 재현성을 위해 실험마다 **실행 당시 Python/R 버전과 패키지 버전**(`pip freeze`, `sessionInfo()`)을 기록한다.
- 사용자가 PC의 Python/R을 업그레이드하면 환경 점검에서 감지해 전용 환경 재생성을 안내한다.
- 사내망 등 인터넷이 막힌 환경을 위한 **오프라인 설치 파일**과 MSI를 별도로 제공한다.

#### 코드 서명과 백신
- **코드 서명 인증서**(OV, 가능하면 EV)로 설치 파일, `Hermes.exe`, 엔진 실행 파일에 서명 → SmartScreen의 "알 수 없는 게시자" 경고를 줄인다.
- 출시 전 Microsoft Defender와 국내 주요 백신(V3, 알약)에서 오탐 여부를 테스트하고, 오탐 시 백신사에 화이트리스트를 신청한다.

#### 제거
- 제어판 "앱 및 기능"에서 제거. 제거할 때 **"내 데이터와 실험 기록도 삭제"** 체크박스 제공 (기본값: 보존).
- API 키는 Windows 자격 증명 관리자에서 함께 삭제.

#### 웹 서비스 확장 대비
- `Runner` 인터페이스: `LocalProcessRunner`(현재) ↔ `ContainerRunner`(웹 서비스용)
- `Storage` 인터페이스: `LocalFsStorage + SQLite`(현재) ↔ `S3 + PostgreSQL`(웹 서비스용)
- UI는 엔진 주소만 바꾸면 웹 서비스에서도 그대로 동작한다.

---

## 12. 비기능 요구사항

| 항목 | 기준 |
|---|---|
| 성능 | 1만 행 이하 데이터, 기본 파라미터 기준 실행 → 결과 표시 10초 이내 |
| 확장성 | 새 알고리즘은 YAML + 템플릿 2개만으로 추가 |
| 재현성 | 같은 ExperimentSpec + 시드 → 같은 결과. 생성 코드를 로컬에서 실행해도 같은 결과 |
| 보안 | 실험마다 자식 프로세스로 격리 실행 (Job Object로 메모리·시간 제한). LLM 생성 코드는 정적 검사 + 사용자 승인 후 실행. 엔진은 127.0.0.1 + 토큰 인증만 허용 |
| 설치 | 설치 파일 실행 → 첫 화면까지 5분 이내. 깨끗한 Windows 10/11, 한글 사용자명, 관리자 권한 없음 환경에서 설치 성공 |
| 시작 속도 | 앱 실행 → 화면 표시 5초 이내, 엔진 준비 10초 이내 |
| 오프라인 | 인터넷 없이 데이터 열기·실행·코드 생성·시각화 모두 동작 (LLM·레퍼런스만 비활성) |
| 자원 사용 | 대기 중 메모리 300MB 이하. 학습 중에도 PC가 멈추지 않도록 실행기 CPU 우선순위를 낮춤 |
| 개인정보 | 원본 데이터는 LLM에 보내지 않음 (요약 통계만). 외부 레퍼런스 검색에는 키워드만 전송. 데이터셋 삭제 기능 |
| 레퍼런스 응답 | 캐시 적중 시 1초, 신규 검색 시 소스 병렬 호출로 5초 이내. 일부 소스 실패 시 나머지 결과만이라도 표시 |
| 안정성 | 실행 실패 시 원인을 사람이 읽을 수 있게 표시하고 헤르메스가 해결 방법 제안 |
| 접근성/국제화 | 한국어 기본, 영어 지원. 키보드 탐색, 색약 친화 팔레트 |

---

## 13. 개발 로드맵

### Phase 0 — 기반 + 패키징 검증 (3주)
- 프로젝트 구조, 레지스트리 스키마 확정, 결과 JSON 포맷 확정
- **패키징 기술 검증**: Tauri 셸 + 엔진 사이드카(전용 venv) + 설치된 R(Rscript) 실행 → 설치 파일 생성 → 깨끗한 Windows VM에서 설치·실행·제거까지 확인
- **환경 점검 마법사**: Python/R 탐지(python.org, Anaconda, py 런처, 레지스트리), 전용 venv 생성, R 패키지 설치
- 테스트 환경 조합: Windows 10/11 × (python.org / Anaconda / Microsoft Store Python) × (R 있음/없음) × 한글 사용자명 × 관리자 권한 없음

### Phase 1 — MVP (6주)

> **구현 현황 (2026-12-02)** — 기능 MVP 완료, 로컬 브라우저 앱 형태로 동작 (`start.bat`). 자세한 내용은 README.md.
> - ✅ CSV 업로드(인코딩·구분자 감지), 예제 4종(Titanic·Iris·**California Housing**(Boston 대체: 윤리 문제로 제외)·mtcars), 타겟·피처 선택, 문제 유형 자동 판별
> - ✅ 통계 3종(OLS·로지스틱·t-검정), 머신러닝 3종(의사결정나무·랜덤포레스트·XGBoost), 레지스트리 기반 제어판
> - ✅ Python 실행 + Python/R 코드 생성 (생성된 R 코드도 통합 테스트에서 Rscript로 실행 검증), 시각화 3탭, 실험 기록·비교, 규칙 기반 헤르메스 해설
> - ✅ (2026-12-03) 실행 중지 버튼, 실행 소스 자동 저장(`python\`·`R\` 날짜 폴더 + 데이터 CSV), git 저장소
> - ✅ (2026-12-03) **Tauri 2 데스크톱 셸 + NSIS 설치 파일** (`desktop/`): 스플래시 → 첫 실행 시 uv로 전용 venv 구성 → 빈 포트에 엔진 → 앱 창 표시, 창 닫으면 엔진 프로세스 트리 종료, 외부 링크는 기본 브라우저. 설치본 소스 저장 위치는 `문서\Hermes`
> - ✅ (2026-12-03) 실행 진행 표시: 진행률 막대·현재 단계(학습·평가·교차검증 k/K)·경과 시간, Python과 R 모두 (생성 코드의 `[진행 NN%] 단계` 줄을 실시간으로 읽고 0.5초 폴링)
> - ⏳ 남은 것: 환경 점검 마법사(R·Claude Code 안내 화면), 실행 토큰, Job Object 메모리 제한, 코드 서명·자동 업데이트
- CSV 업로드 + 예제 3종(Iris, Titanic, Housing), 타겟·피처 선택, 문제 유형 자동 판별
- 통계 파트: 선형회귀, 로지스틱 회귀, t-검정
- 머신러닝 파트: 의사결정나무, 랜덤포레스트, XGBoost
- 레지스트리 기반 하이퍼파라미터 제어판
- 실행 → Python 실행 + Python/R 코드 생성
- 시각화: 데이터 탐색 기본 4종 + 모델 결과 기본 차트
- 실험 기록 목록
- 실행 중지 버튼, 자원 제한, 엔진 비정상 종료 시 자동 재시작
- 설치 파일(NSIS) + 자동 업데이트 + 코드 서명 → **내부 테스터 배포 (베타)**

### Phase 1.5 — 배포 안정화 (2주)
- 백신 오탐 테스트(Defender, V3, 알약), SmartScreen 평판 확보
- 설치 실패 시 진단 로그 수집 (사용자 동의 시 내보내기)
- 오프라인 설치 파일, MSI(기업용) 생성

### Phase 2 — 헤르메스 지능화 (4주)

> **구현 현황 (2026-12-03)** — ✅ Claude Code 연동 대화(9.5): 실시간 답변, 대화 이어가기, 웹 검색 기반 레퍼런스 찾기, 설정 변경안 [적용], 대화 기록 저장.
> ✅ **R 실행 비교** ([⇄ Python vs R] 탭): Python이 남긴 테스트 행 번호(`test_rows.txt`)를 R에 넘겨 **같은 학습/테스트 행**으로 Rscript 실행 → 지표·계수 비교표 + 판정(일치/거의 같음/차이). 통계 모델(OLS·로지스틱·t-검정)과 XGBoost는 소수점 6자리까지 일치를 통합 테스트로 확인. R 결과 저장 코드는 실행 때만 덧붙여 사용자용 .R 파일은 깨끗하게 유지.
> ✅ **교차검증** (3·5·10겹, 분류는 층화): 조각별 점수·평균 ± 표준편차, 한 번 나눈 테스트 점수와 비교해 분할 운 판정(헤르메스 해설). R 코드도 같은 조각(`cv_folds.txt`)으로 실행해 CV 평균까지 비교 — 통계 모델은 CV 평균도 일치 확인.
> ✅ **알고리즘 확대 1차** — 통계 5종(+ 일원분산분석·Welch ANOVA + Tukey 사후검정, Mann-Whitney U), 머신러닝 6종(+ LightGBM, SVM, KNN). SVM·KNN은 표준화 + 순열 중요도. 새 검정 5개 경우 모두 R과 소수점 6자리 일치(Tukey p 포함) 통합 테스트로 확인.
> ✅ **목표 대화 → 분석 전략 → 시나리오** — 데이터 패널의 [헤르메스에게 분석 목표 말하기]에서 목표를 말하면 Claude Code가 목표 해석·분석 전략과 시나리오 2~4개(모델·타겟·피처/그룹·CV·하이퍼파라미터)를 제안. 시나리오는 엔진의 실행 전 검증(build_spec)을 통과한 것만 카드로 보이고 [▶ 이 시나리오로 실행] 한 번에 실행. 모델 목록은 규칙상 불가 = 비활성, 목표에 비춰 의미가 적음 = 흐리게 + 이유(선택은 가능), 추천 = ★. 데이터 패널과 결과 패널의 대화는 하나로 이어짐.
> ⏳ 하이퍼파라미터 자동 탐색, 레퍼런스를 실험에 저장, 나머지 알고리즘(이원분산분석·카이제곱·포아송 등)
- 헤르메스 해설, 알고리즘·파라미터 추천, 채팅
- R 실행기 연동 (R로 실제 실행, Python 결과와 비교)
- 알고리즘 확대 (4장 전체), 교차검증, 실험 비교 시각화
- **레퍼런스 v1**: 알고리즘 원전(내장) + Kaggle·GitHub·논문 검색, 레퍼런스 패널, 실험에 저장

### Phase 2.5 — 레퍼런스 인사이트 (3주)
- 헤르메스 인사이트 추출 (출처 번호 필수) → ExperimentSpec 변경안 → [새 실험 만들기]
- 벤치마크 참고 범위 표시, 결과가 낮을 때 자동 레퍼런스 제안
- 참고문헌 내보내기 (BibTeX / APA)

### Phase 3 — 고급 기능 (6주)
- 하이퍼파라미터 튜닝 모드 (Grid/Random/Bayesian)
- 자율 실험 모드 (레퍼런스 아이디어를 실험 후보로 활용), 리더보드
- SHAP, 학습 곡선
- .ipynb / .Rmd / 보고서(PDF) 내보내기
- 코드 편집 후 재실행

### Phase 4 — 확장
- 신규 파트: 비지도 학습, 시계열, 딥러닝, 생존분석
- 프로젝트 파일(.hermes) 저장·열기로 실험을 다른 PC와 공유
- 학습된 모델 내보내기(pickle/RDS) 및 로컬 예측 기능
- GPU(CUDA) 가속 옵션 (XGBoost·LightGBM·딥러닝 파트)
- Windows ARM64 정식 지원
- (수요 확인 시) 웹 서비스 버전: `ContainerRunner` + 계정·팀 공유

---

## 14. 성공 지표 (KPI)

| 지표 | 목표 (MVP 이후 3개월) |
|---|---|
| 설치 성공률 | 97% 이상 (설치 시도 대비 첫 실행 성공) |
| 첫 실험까지 걸린 시간 (설치 완료 → 첫 결과) | 중앙값 3분 이내 |
| 실행 성공률 | 95% 이상 |
| 생성 코드 로컬 재현 성공률 (내부 테스트) | Python 100%, R 95% 이상 |
| 코드 다운로드/복사 비율 | 실험의 30% 이상 |
| 사용자당 평균 실험 수 | 세션당 5회 이상 |
| 레퍼런스 인사이트 적용률 | 제시된 인사이트 중 20% 이상이 [새 실험 만들기]로 이어짐 |
| 인사이트 적용 후 성능 개선 | 적용 실험의 40% 이상이 직전 실험보다 주요 지표 개선 |

---

## 15. 리스크와 대응

| 리스크 | 영향 | 대응 |
|---|---|---|
| R과 Python 구현 차이로 결과가 다름 | 신뢰도 하락 | 기본 실행 언어 명시, 차이 안내 문구, 대응표 문서화 |
| 생성 코드가 사용자 PC를 손상 | 파일 손실, PC 멈춤 | 템플릿 코드 우선, LLM 코드는 정적 검사 + 사용자 승인, Job Object 자원 제한, 실험별 작업 폴더 |
| 대용량 CSV | PC 메모리 부족, 멈춤 | RAM 대비 크기 경고, 샘플링 미리보기, 메모리 상한, 비동기 실행 |
| 한글 사용자명·경로 문제 | R/Python 실행 실패 | 설치 시 경로 검사 후 영문 경로 제안, 작업 폴더는 항상 영문 경로, UTF-8 모드 |
| 사용자 PC의 Python/R 환경이 제각각 | 탐지 실패, 패키지 설치 실패 | 여러 경로로 탐지 + 수동 지정, 전용 venv·전용 R 라이브러리로 격리, 점검 마법사에서 원인 표시 |
| Python 최신 버전(예: 3.14)에 일부 패키지 미지원 | 전용 환경 생성 실패 | 지원 버전 범위 명시, 여러 Python이 있으면 지원 버전을 우선 추천, uv로 지원 Python 자동 설치 옵션 |
| Microsoft Store의 `python.exe` 바로가기 | 실제 Python이 없는데 있는 것으로 오인 | `WindowsApps` 경로의 바로가기는 실제 실행해서 버전 확인 후 판단 |
| 패키지 설치 시 인터넷·프록시 필요 | 첫 실행 실패 | 프록시 설정 지원, 오프라인용 패키지 묶음(wheel/zip) 제공 |
| 백신 오탐·SmartScreen 경고 | 설치 거부, 신뢰도 하락 | 코드 서명 인증서, 출시 전 주요 백신 테스트·화이트리스트 신청 |
| 사용자 PC 사양 편차 | 느린 학습, 불만 | 시스템 요구사항 명시, 데이터 크기·PC 사양 기반 예상 시간 표시, 무거운 설정은 헤르메스가 경고 |
| 사용자 환경 다양성 (기업 보안 정책, 프록시) | 엔진 실행·외부 연결 실패 | 프록시 설정 지원, 오프라인 모드, MSI 배포, 진단 로그 |
| 업데이트 후 결과 재현 불가 | 신뢰도 하락 | 실험마다 Python/R·패키지 버전 기록, uv.lock으로 버전 고정, 변경 시 안내 |
| LLM 해설의 환각 | 잘못된 해석 | 수치는 결과 JSON에서만 인용, 해설에 근거 지표 표시 |
| 알고리즘 수가 늘며 유지보수 부담 | 개발 속도 저하 | 레지스트리 + 템플릿 구조, 알고리즘별 자동 회귀 테스트 |
| 한글/인코딩 문제 (CP949 CSV) | 업로드 실패 | 인코딩 자동 감지 + 수동 선택 |
| 외부 콘텐츠 저작권·약관 위반 | 법적 문제 | 공식 API만 사용, 메타데이터·요약·링크만 저장, 원문 코드 복제 금지, 라이선스 표시 |
| 외부 API 호출 한도·장애·약관 변경 | 레퍼런스 기능 중단 | 캐싱, 소스별 장애 격리, 커넥터 구조로 소스 교체 가능하게 설계 |
| 레퍼런스 인사이트의 환각·과장 | 잘못된 실험 방향 | 출처 번호 없는 통찰은 표시 안 함, 원문 링크 필수, 벤치마크는 "참고용" 명시 |
| 검색어로 민감 정보 유출 | 개인정보·영업비밀 노출 | 데이터 값은 쿼리에 넣지 않음, 검색 전 쿼리 확인·수정 단계, 외부 검색 끄기 옵션 |

---

## 16. 결정이 필요한 사항 (Open Questions)

### 결정됨
| # | 항목 | 결정 | 일자 |
|---|---|---|---|
| D1 | 배포 형태 | **Windows PC 설치형 데스크톱 앱** (Tauri). 웹 서비스는 수요 확인 후 확장 | 2026-12-02 |
| D4 | R·Python 런타임 | **PC에 설치된 R·Python 사용** (내장하지 않음). 헤르메스 전용 venv·R 라이브러리로 격리 | 2026-12-02 |
| D2 | 레퍼런스·LLM API 키 | 사용자가 각자 등록 (Windows 자격 증명 관리자에 저장) | 2026-12-02 (D1에 따라) |
| D3 | 계정 기능 | MVP에는 로그인 없음. 실험 기록은 로컬 SQLite에 저장 | 2026-12-02 (D1에 따라) |
| D5 | LLM 연결 | **설치된 Claude Code CLI(사용자 구독) 호출**. API 키 방식은 배포용 선택지로 후순위 (9.5) | 2026-12-03 |

### 미결정
1. **기본 실행 언어**: Python 고정 + R은 코드 생성만 할지, 사용자가 실행 언어를 고르게 할지?
3. **대상 사용자 우선순위**: 교육용(설명 중심)과 실무용(속도·튜닝 중심) 중 무엇을 먼저 할지?
4. **확장 파트 우선순위**: 비지도 / 시계열 / 딥러닝 중 다음 파트는?
5. **레퍼런스 소스 범위**: 초기 소스를 Kaggle·GitHub·arXiv로 시작할지, Hugging Face·OpenML 등도 MVP에 넣을지?
6. **배포·판매 방식**: 무료 배포 / 라이선스 키 판매 / 기업용 MSI 별도 계약 중 무엇으로 할지? 배포 채널은 자체 홈페이지 / Microsoft Store / winget 중 어디로 할지?
7. **Claude API 키가 없는 사용자**: 헤르메스 AI 기능을 아예 끌지, 체험용 크레딧을 제공할지?

---

## 부록 A. 프로젝트 디렉터리 구조 (제안)

```
hermes/
├── desktop/                   # Tauri 2 데스크톱 셸
│   └── src-tauri/
│       ├── src/               # 엔진 사이드카 실행·종료, 토큰 발급, 업데이트
│       ├── tauri.conf.json    # 번들(NSIS/MSI), 사이드카, 업데이터 설정
│       └── icons/
├── frontend/                  # React + Vite (정적 빌드 → Tauri에 포함)
│   ├── src/
│   ├── components/
│   │   ├── data-panel/
│   │   ├── model-panel/
│   │   ├── hyperparam-panel/  # 레지스트리 스키마 → 위젯 자동 생성
│   │   ├── viz-panel/
│   │   ├── code-panel/
│   │   ├── reference-panel/
│   │   └── hermes-chat/
│   └── lib/api.ts
├── backend/                   # 헤르메스 엔진 (FastAPI, 127.0.0.1 전용)
│   ├── api/
│   ├── services/
│   │   ├── dataset.py
│   │   ├── registry.py
│   │   ├── codegen.py
│   │   ├── experiment.py
│   │   ├── hermes_agent.py
│   │   └── references/        # 레퍼런스 서비스
│   │       ├── base.py        # 커넥터 공통 인터페이스
│   │       ├── kaggle.py
│   │       ├── github.py
│   │       ├── papers.py      # arXiv · Semantic Scholar · OpenAlex
│   │       └── insights.py    # 인사이트 추출 → ExperimentSpec 변경안
│   └── models/
├── registry/                  # 선언형 알고리즘 정의
│   ├── statistics/
│   └── machine_learning/
├── templates/                 # 코드 템플릿
│   ├── python/
│   └── r/
├── runners/                   # 실행기 (Runner 인터페이스)
│   ├── base.py
│   ├── local_process.py       # 자식 프로세스 + Windows Job Object 제한
│   └── static_check.py        # LLM 생성 코드 정적 검사
├── runtimes/                  # 런타임 탐지·전용 환경 구성
│   ├── detect.py              # Python/R 탐지 (PATH, py 런처, conda, 레지스트리)
│   ├── python/                # pyproject.toml + uv.lock (전용 venv 패키지 버전 고정)
│   └── r/                     # 필요 R 패키지 목록, 전용 라이브러리 설치 스크립트
├── installer/                 # NSIS 사용자 정의 스크립트, 코드 서명, 오프라인 설치 파일
├── examples/                  # 예제 CSV
├── tests/
│   └── windows-vm/            # 깨끗한 Win10/11, 한글 사용자명 설치 테스트 시나리오
└── docs/
```

---

## 부록 B. 개발 PC 환경 점검 결과 (2026-12-02)

| 항목 | 결과 | 비고 |
|---|---|---|
| Python ① | `C:\Python314\python.exe` — **3.14.0** | 기본 `python`. statsmodels·xgboost·lightgbm 미설치 |
| Python ② | `C:\Users\user\anaconda3\python.exe` — **3.12.3** | 실험 패키지 전부 설치됨 (pandas, sklearn, statsmodels, scipy, xgboost, lightgbm, matplotlib, seaborn, fastapi, jinja2) |
| Python ③ | `...\WindowsApps\python.exe` | Microsoft Store 바로가기 (탐지 시 제외 대상 예시) |
| R | `C:\Program Files\R\R-4.5.1` — **4.5.1** | 처음엔 PATH에 없었음 → 사용자 PATH에 `...\R-4.5.1\bin` 등록 완료. (일반 사용자 PC는 PATH에 없을 수 있으므로 헤르메스는 레지스트리 탐지를 기본으로 유지) |
| R 패키지 | jsonlite, broom, ranger, randomForest, glmnet, xgboost, lightgbm, e1071, rpart, MASS, sandwich, nnet, kknn, ggplot2, tidyverse | **전부 설치·로드 확인 완료** (사용자 라이브러리 `%LOCALAPPDATA%\R\win-library\4.5`) |

**개발 시 권장**
- 헤르메스 전용 venv는 **Python 3.12 기준**으로 만든다 (패키지 호환성이 가장 안정적). 3.14에서도 동작하는지는 CI에서 별도로 확인.
- R은 `C:\Program Files\R\R-4.5.1\bin\Rscript.exe`를 직접 호출한다.
- 이 PC 자체가 "Python 여러 개 + R이 PATH에 없음"이라는 대표적인 사용자 환경이므로, 환경 점검 마법사의 첫 번째 테스트 케이스로 쓴다.
