# ⚚ Hermes — AI 데이터과학자 (MVP)

데이터를 올리고 → 타겟을 고르고 → 알고리즘·하이퍼파라미터를 정해 **실행**하면,
헤르메스가 모델을 학습·평가하고 **실제로 실행한 Python 코드와 같은 설정의 R 코드**, 시각화, 해설을 돌려줍니다.
기획서: [plan.md](plan.md)

## 실행

```bat
start.bat
```
엔진(`127.0.0.1:8765`)이 켜지고 브라우저가 열립니다. 처음 실행 시 화면을 빌드합니다.

필요한 것: [uv](https://docs.astral.sh/uv/) (Python 3.12 환경 자동 구성), Node.js 20+ (최초 빌드), R 4.2+ (선택 — 생성된 R 코드 실행용)

개발 모드(자동 재시작 + Vite HMR): `dev.bat` → http://127.0.0.1:5173

### 데스크톱 앱 (Tauri)

```bat
cd desktop
npm install
npm run dev      :: 개발 실행 — 저장소의 backend\.venv 사용, 소스는 프로젝트 python\, R\ 에 저장
npm run build    :: 설치 파일 → desktop\src-tauri\target\release\bundle\nsis\Hermes AI_0.1.0_x64-setup.exe
```

설치본 동작: 스플래시 → (처음 한 번) `%LOCALAPPDATA%\HermesAI\venv`에 분석 패키지 설치 → 빈 포트에 엔진 실행 → 앱 창에 화면 표시.
창을 닫으면 엔진·실행 중인 실험까지 함께 종료됩니다. 설치본의 실행 소스는 `문서\Hermes\python`, `문서\Hermes\R`에 저장되고, 엔진 로그는 `%LOCALAPPDATA%\HermesAI\logs\engine.log`입니다.
빌드에는 Rust(MSVC)와 Visual Studio C++ Build Tools가 필요합니다. 설치 파일에는 uv가 포함되어, 받는 PC에는 uv가 없어도 됩니다 (Python 3.12가 없으면 uv가 내려받음).

## MVP 기능

| 영역 | 내용 |
|---|---|
| 데이터 | CSV 업로드(UTF-8/CP949, `,` `;` 탭 자동 감지), 예제 50종(과제별로 묶어 표시 — 분류: Titanic·Iris·유방암·손글씨 숫자 / 회귀: California Housing·mtcars·당뇨병·스위스 출산율·뉴욕 대기질 / 군집: 와인·쇼핑몰 고객·미국 주별 범죄·올드 페이스풀·피지 지진 / 이상치: 카드 부정 거래·설비 센서 / 차원축소: 미국 50개 주 지표·와인 PCA·판사 평가·주별 범죄 PCA·성격 5요인 설문·과목 성적·면역세포 유전자 발현·손글씨 숫자 t-SNE·스위스 롤 / 특성 선택: 잡음 속 진짜 피처·신용 연체·당뇨 Lasso·유방암 RFE·자동차 연비 RFE / 특성 추출: 섞인 센서 신호(ICA)·쇼핑 성향·기사 토픽·손글씨 숫자 부품(NMF) / 시계열: 항공 승객(ARIMA·홀트-윈터스)·마우나로아 CO₂·나일강 유량·영국 가스 소비·노팅엄 기온·캐나다 스라소니·매장 일별 매출·건물 시간별 전력 / 생존분석: 폐암 환자(KM·Cox)·재향군인 폐암 임상시험(KM·Cox)·원발성 담즙성 간경화·구독 고객 이탈·설비 고장 — 출처·라이선스는 `examples/catalog.yaml`, 합성 데이터는 `examples/make_examples.py`로 재생성), 타겟·피처 선택, 회귀/분류 자동 판별 |
| 통계 파트 | 선형회귀(OLS, 강건 표준오차), 로지스틱 회귀(logit/probit), 독립표본 t-검정(Welch/Student), 일원분산분석(F/Welch + Tukey 사후검정), Mann-Whitney U |
| 머신러닝 파트 | 의사결정나무, 랜덤포레스트, XGBoost, LightGBM, SVM, KNN (회귀·분류) |
| 머신러닝 파트 (추가) | 엑스트라 트리, 그래디언트 부스팅, 규제 선형·로지스틱 회귀(Ridge·Lasso·ElasticNet), 에이다부스트·나이브 베이즈(분류) — R: ranger·gbm·glmnet·adabag·e1071 |
| 신경망 파트 | 다층 퍼셉트론(MLP, scikit-learn / R nnet), 심층 신경망(PyTorch: 층 구성·드롭아웃·배치 정규화·조기 종료, Python 전용) — 학습 곡선(손실·검증 점수) 표시. PyTorch는 **선택 설치**: 처음 고를 때 [PyTorch (CPU) 설치] 버튼으로 헤르메스 전용 환경에 설치(약 500MB) |
| 차원축소 파트 | **PCA**, **요인분석**(최대우도 + varimax, Python은 R factanal과 같은 식으로 구현), **t-SNE**(5천 행 이하) — 타겟 없이 피처만 사용. 정답 비교 열(선택)은 지도에 색을 칠하고 줄인 공간에서의 그룹 분리도(실루엣)를 잼. 지표: 설명 분산·누적 80% 주성분 수(PCA), KMO·Bartlett·적합도 검정 p·잔차 상관 RMSR(요인분석), KL 발산(t-SNE), 공통 지표 이웃 보존도(trustworthiness). 그래프: 바이플롯(변수 방향 화살표)·요인 점수 지도·t-SNE 지도, 스크리 그래프, 적재량 히트맵, 공통성. [📥 새 데이터셋으로 불러오기] → PC1… 열을 피처로(정답 열이 있으면 타겟으로) 지도학습 준비. R: prcomp, factanal, Rtsne — PCA·요인분석은 Python과 소수 여러 자리까지 같고, t-SNE는 이웃 겹침 비율로 비교 |
| 특성 선택·추출 파트 | **선택**: 상호정보량(필터, KSG 추정), **RFE**(기준 선형 모델로 하나씩 제거, 범주형은 원-핫 묶음 단위), **Lasso 선택**(L1, 규제 세기 = λ_max 비율), **순열 중요도**(랜덤포레스트, 학습 데이터 안의 검증 조각) — 학습 데이터로만 고르고, 같은 기준 모델(Ridge·로지스틱)로 **전체 피처 vs 고른 피처**를 테스트에서 비교. [✅ 피처에 적용] → 고른 피처만 남기고 랜덤포레스트로 전환. **추출**: **ICA**(백색화 + FastICA, 평균 첨도), **NMF**(NNDSVDa 시작 + 곱셈 갱신, 재구성 오차·희소성) — 차원축소 화면(지도·적재량·새 데이터셋으로 불러오기)을 그대로 씀. R: fastICA, 직접 구현한 NMF·KSG 상호정보량, glmnet, ranger — ICA·NMF·RFE·Lasso(회귀)는 Python과 같은 결과, 상호정보량·순열 중요도는 고른 피처의 겹침(자카드)·순위 상관으로 비교 |
| 시계열 파트 | **ARIMA**(계절 ARIMA, 로그 변환, AIC 차수 자동 탐색), **홀트-윈터스**(R HoltWinters와 같은 시작값·목적식) — 값 열 + 시간 열(선택). 시간 간격으로 계절 주기 자동 추정(15분·30분·시간·평일·일·주·월·분기), 정렬·중복·간격 점검, 중간 빈 값 직선 보간. 마지막 구간으로 검증(RMSE·MAE·MAPE·단순 예측 대비 개선·Ljung-Box) 후 전체로 다시 학습해 미래 예측(95% 구간). 그래프: 실제·검증 예측·미래 예측, 잔차 ACF. R: stats arima·HoltWinters — 예측값이 소수 여러 자리까지 같음 |
| 생존분석 파트 | **카플란-마이어**(그룹별 곡선·로그순위 검정·중앙 생존시간과 신뢰구간), **Cox 비례위험 회귀**(Efron 동점, 위험비·일치도 C-index·우도비 검정, 위험 점수 3그룹 곡선) — 시간 열 + 사건 여부 열(0/1·참/거짓·'이탈/유지'처럼 두 값이면 자동 해석), 중도절단 행도 사용. R: survival survfit·survdiff·coxph(+ cox.zph 비례위험 점검) — Python과 소수 6자리까지 같음 |
| 비지도학습 파트 | **군집**: K-평균, 계층적 군집(1만 행 이하), DBSCAN, 가우시안 혼합(GMM) / **이상치 탐지**: 아이솔레이션 포레스트, LOF — 타겟 없이 피처만 사용(전체 행, 분할 없음). 선택한 **정답 비교 열**(학습엔 안 씀)이 있으면 ARI·NMI·교차표(군집) 또는 ROC-AUC·정밀도·재현율(이상치)로 실제와 비교. 실루엣·Calinski-Harabasz·Davies-Bouldin, 군집별 특징(z값) 표, 이상 점수 상위 행 표. 그래프: 주성분 2D 지도, 군집 크기, 특징 히트맵, 군집 수 고르기(실루엣·엘보·BIC), 덴드로그램, k-거리(eps 추천), 이상 점수 분포. [💾 결과 CSV 저장] → `results\날짜\*.csv`, [📥 새 데이터셋으로 불러오기] → 군집 번호를 타겟으로 의사결정나무를 바로 준비(군집 규칙 설명). R: stats kmeans·hclust, dbscan, mclust, isotree — Python vs R은 지표와 함께 행별 일치도(군집 ARI, 이상치 자카드·점수 순위 상관) 비교 |
| 제어판 | `registry/*.yaml` 정의에서 하이퍼파라미터 위젯 자동 생성, 범위 검증 |
| 코드 | 실행 전 미리보기, 실행된 Python 코드 + 대응 R 코드(rpart/ranger/xgboost/lm/glm/t.test), 복사·다운로드, [▶ Python/R 콘솔에서 실행] — 새 콘솔 창에서 실행하고 끝나면 `>>>`/`>` 에서 변수(model, df …)를 이어서 다룸, 그래프 창 표시, R 탭 [RStudio로 열기] — 실험 폴더를 RStudio 프로젝트로 열고 experiment.R을 편집기에 띄움 |
| 교차검증 | 3·5·10겹 (분류는 층화) — 조각별 점수, 평균 ± 표준편차, 한 번 나눈 테스트 점수가 운이었는지 판정. Python·R 코드 모두 생성 |
| Python vs R | R 코드를 실제로 실행해 Python 결과와 비교 — 같은 학습/테스트 행 사용, 지표·계수 비교표와 일치 판정 (R 4.2+ 필요) |
| 시각화 | 데이터 탐색(분포·상관 히트맵·결측치), 모델 결과(혼동행렬·ROC·실제vs예측·잔차·변수 중요도·계수 신뢰구간·그룹 박스플롯), 실험 비교 |
| 헤르메스 | 데이터 요약, 결과 해설, 과적합 감지와 다음 실험 제안 (규칙 기반) |
| 분석 목표 → 시나리오 | 데이터를 불러온 뒤 데이터 패널에서 목표를 말하면 헤르메스가 분석 전략과 실행 가능한 시나리오(모델·타겟·피처·CV)를 제안 → [▶ 이 시나리오로 실행]. 모델 목록에 목표 기준 추천(★)·비추천(흐리게) 표시 |
| 헤르메스 해설 | 결론 한 줄과 핵심 지표 → 결과 해석 → 하이퍼파라미터의 의미(이번 값의 효과) → 왜 이 모델인가 → 문제점과 개선점(이번 결과에서 발견 + 모델의 일반적 한계) → 해볼 만한 시도. 수치는 모두 실행 결과에서 가져오고, 모델 설명은 레지스트리 `guide`에 있음 |
| 하이퍼파라미터 자동 탐색 | 머신러닝 모델에서 [🎯 자동 탐색] → 후보 조합을 학습 데이터 교차검증으로 비교하고 최적값으로 실행 (테스트 데이터는 탐색에 쓰지 않음) |
| 헤르메스와 대화 | PC에 로그인된 AI CLI로 답변 — API 키 불필요. 맨 위 🤖에서 **Claude Code**(Sonnet/Opus/Haiku) · **ChatGPT**(Codex CLI, `npm i -g @openai/codex` + `codex login`) · **Gemini**(Antigravity CLI `agy`, `winget install Google.AntigravityCLI` + Google 로그인 — 개인 계정의 Gemini CLI 로그인은 Google이 지원 종료) 중 선택. 모든 AI는 웹 검색만 쓰고 파일 읽기·명령 실행 도구는 꺼 둠. 결과 해설·질문, 웹 검색 레퍼런스(Kaggle·GitHub·논문), 설정 변경안 [적용]. 원본 행은 보내지 않음 |
| 기록 | 실험마다 설정·결과·코드를 로컬 SQLite에 저장, 다시 불러오기. 맨 위 실험 기록 목록은 날짜별(오늘·어제·12월 2일 (화) …)로 묶고 시각 표시 |
| 모델 저장 · 예측 | 실행한 머신러닝·회귀 모델을 [💾 모델 저장] → `models\날짜\*.zip`(model.joblib + predict.py + 사용법). [🔮 새 데이터로 예측하기] → CSV를 올리면 예측값(분류는 클래스별 확률)을 붙인 `predictions\날짜\*_예측_expN.csv` 저장·미리보기. 새 데이터에 타겟 열이 있으면 성능도 계산. 통계 검정(t-검정·ANOVA 등)은 해당 없음 |

실행한 소스 자동 저장: `python\날짜\알고리즘_데이터.py`, `R\날짜\알고리즘_데이터.R` (같은 날 재실행 시 `_2`, `_3`…). 기본 위치: `start.bat`은 프로젝트 폴더, 설치본은 `문서\Hermes`

저장 폴더는 상단 **⚙ 설정**에서 바꿀 수 있고(CSV 함께 저장 켜기/끄기 포함), 설정은 `%LOCALAPPDATA%\HermesAI\settings.json`에 저장됩니다.

데이터·실험 저장 위치: `%LOCALAPPDATA%\HermesAI` (환경 변수 `HERMES_DATA_DIR`로 변경). 이전 버전이 `%LOCALAPPDATA%\Hermes`에 둔 헤르메스 데이터는 처음 실행할 때 자동으로 옮겨집니다 (그 폴더의 다른 프로그램 파일은 건드리지 않음).

## 구조

```
registry/          알고리즘 정의 (YAML) — 알고리즘 추가 = YAML 1개 + 템플릿
templates/         코드 생성 템플릿 (python/*.py.j2, r/*.R.j2)
backend/app/       엔진 (FastAPI): datasets · codegen · runner · hermes · store
backend/tests/     통합 테스트 — 모든 알고리즘을 실제 실행하고 생성된 R 코드도 Rscript로 실행
frontend/          화면 (React + Vite + Plotly)
examples/          예제 CSV + catalog.yaml
```

## 테스트

```bat
cd backend
uv run pytest -q
```

## 다음 단계 (plan.md 13장)
- 환경 점검 화면(R·Claude Code 안내), 실행 자원 제한·진행 표시, 코드 서명·자동 업데이트
- 레퍼런스를 실험에 저장
- 확장 후보: Prophet, 표 데이터용 TabNet (plan.md 4.4)

> 보안: 엔진은 127.0.0.1에서만 듣고, 다른 호스트 이름(DNS 리바인딩)과 다른 웹사이트에서 온 변경 요청(Origin/Sec-Fetch-Site 검사)은 거부합니다.
