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

## MVP 기능

| 영역 | 내용 |
|---|---|
| 데이터 | CSV 업로드(UTF-8/CP949, `,` `;` 탭 자동 감지), 예제 4종(Titanic, Iris, California Housing, mtcars), 타겟·피처 선택, 회귀/분류 자동 판별 |
| 통계 파트 | 선형회귀(OLS, 강건 표준오차), 로지스틱 회귀(logit/probit), 독립표본 t-검정(Welch/Student) |
| 머신러닝 파트 | 의사결정나무, 랜덤포레스트, XGBoost (회귀·분류) |
| 제어판 | `registry/*.yaml` 정의에서 하이퍼파라미터 위젯 자동 생성, 범위 검증 |
| 코드 | 실행 전 미리보기, 실행된 Python 코드 + 대응 R 코드(rpart/ranger/xgboost/lm/glm/t.test), 복사·다운로드 |
| 시각화 | 데이터 탐색(분포·상관 히트맵·결측치), 모델 결과(혼동행렬·ROC·실제vs예측·잔차·변수 중요도·계수 신뢰구간·그룹 박스플롯), 실험 비교 |
| 헤르메스 | 데이터 요약, 결과 해설, 과적합 감지와 다음 실험 제안 (규칙 기반) |
| 헤르메스와 대화 | PC에 로그인된 **Claude Code**(`claude -p`)로 답변 — API 키 불필요. 결과 해설·질문, 웹 검색 레퍼런스(Kaggle·GitHub·논문), 설정 변경안 [적용]. 원본 행은 보내지 않음 |
| 기록 | 실험마다 설정·결과·코드를 로컬 SQLite에 저장, 다시 불러오기 |

실행한 소스 자동 저장: `python\날짜\알고리즘_데이터.py`, `R\날짜\알고리즘_데이터.R` (같은 날 재실행 시 `_2`, `_3`…, 위치는 환경 변수 `HERMES_SOURCE_DIR`로 변경)

데이터·실험 저장 위치: `%LOCALAPPDATA%\Hermes` (환경 변수 `HERMES_DATA_DIR`로 변경)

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
- Phase 0 잔여: Tauri 데스크톱 셸, 환경 점검 마법사, 실행 토큰·Job Object 메모리 제한
- Phase 2: LLM 해설·대화, R로 실행해 Python 결과와 비교, 레퍼런스(Kaggle·GitHub·논문)
