"""엔진 통합 테스트: 예제 데이터 × 모든 알고리즘을 실제로 실행하고, 생성된 R 코드도 Rscript로 돌려 본다."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

os.environ["HERMES_DATA_DIR"] = tempfile.mkdtemp(prefix="hermes_test_")
os.environ["HERMES_SOURCE_DIR"] = os.environ["HERMES_DATA_DIR"]  # 테스트 소스가 프로젝트 python/, R/에 쌓이지 않게

from fastapi.testclient import TestClient  # noqa: E402

from app import codegen, runner, store  # noqa: E402
from app.config import EXPERIMENTS_DIR  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)
RSCRIPT = runner.find_rscript()

FAST = {"n_estimators": 50}
TITANIC = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
IRIS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
HOUSING = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]

CASES = [
    # (예제, 알고리즘, 타겟, 피처, 그룹, 하이퍼파라미터, 기대 지표)
    ("titanic", "decision_tree", "survived", TITANIC, None, {"max_depth": 4}, "roc_auc"),
    ("titanic", "random_forest", "survived", TITANIC, None, FAST, "roc_auc"),
    ("titanic", "xgboost", "survived", TITANIC, None, FAST, "roc_auc"),
    ("titanic", "logit", "survived", TITANIC, None, {"link": "logit"}, "roc_auc"),
    ("titanic", "logit", "survived", ["pclass", "sex", "age"], None, {"link": "probit", "threshold": 0.4}, "accuracy"),
    ("iris", "decision_tree", "species", IRIS, None, {"criterion": "entropy"}, "f1_macro"),
    ("iris", "random_forest", "species", IRIS, None, {**FAST, "max_features": "all"}, "accuracy"),
    ("iris", "xgboost", "species", IRIS, None, FAST, "accuracy"),
    ("california_housing", "ols", "median_house_value", HOUSING, None, {"cov_type": "HC3"}, "r2"),
    ("california_housing", "random_forest", "median_house_value", HOUSING, None, {**FAST, "max_depth": 12}, "r2"),
    ("california_housing", "xgboost", "median_house_value", HOUSING, None, FAST, "r2"),
    ("california_housing", "decision_tree", "median_house_value", HOUSING, None, {}, "rmse"),
    ("mtcars", "ttest", "mpg", [], "am", {"equal_var": False}, "p_value"),
    ("mtcars", "ttest", "mpg", [], "am", {"equal_var": True, "alternative": "less"}, "p_value"),
    ("mtcars", "ols", "mpg", ["wt", "hp", "cyl"], None, {}, "r2"),
    ("titanic", "lightgbm", "survived", TITANIC, None, FAST, "roc_auc"),
    ("titanic", "svm", "survived", TITANIC, None, {}, "roc_auc"),
    ("titanic", "knn", "survived", TITANIC, None, {"n_neighbors": 7}, "roc_auc"),
    ("iris", "lightgbm", "species", IRIS, None, {**FAST, "min_child_samples": 5}, "accuracy"),
    ("iris", "svm", "species", IRIS, None, {"kernel": "linear"}, "accuracy"),
    ("iris", "knn", "species", IRIS, None, {"weights": "distance", "p": 1}, "accuracy"),
    ("california_housing", "lightgbm", "median_house_value", HOUSING, None, FAST, "r2"),
    ("california_housing", "knn", "median_house_value", HOUSING, None, {"n_neighbors": 10}, "r2"),
    ("mtcars", "svm", "mpg", ["wt", "hp", "cyl"], None, {"C": 10.0}, "rmse"),
    ("mtcars", "lightgbm", "mpg", ["wt", "hp", "cyl"], None, {**FAST, "min_child_samples": 3}, "r2"),
    ("mtcars", "anova", "mpg", [], "cyl", {}, "eta_squared"),
    ("mtcars", "anova", "mpg", [], "cyl", {"equal_var": False}, "F"),
    ("iris", "anova", "sepal_width", [], "species", {"alpha": 0.01}, "p_value"),
    ("mtcars", "mannwhitney", "mpg", [], "am", {}, "U"),
    ("mtcars", "mannwhitney", "hp", [], "vs", {"alternative": "greater"}, "rank_biserial"),
    # 추가 지도학습 · 신경망
    ("titanic", "linear_model", "survived", TITANIC, None, {"penalty": "lasso", "alpha": 0.1}, "roc_auc"),
    ("titanic", "extra_trees", "survived", TITANIC, None, FAST, "roc_auc"),
    ("titanic", "gradient_boosting", "survived", TITANIC, None, {"n_estimators": 50}, "roc_auc"),
    ("titanic", "adaboost", "survived", TITANIC, None, {"n_estimators": 30}, "roc_auc"),
    ("titanic", "naive_bayes", "survived", TITANIC, None, {}, "roc_auc"),
    ("titanic", "mlp", "survived", TITANIC, None, {"max_iter": 200}, "roc_auc"),
    ("iris", "linear_model", "species", IRIS, None, {"penalty": "elasticnet", "alpha": 0.01}, "accuracy"),
    ("iris", "gradient_boosting", "species", IRIS, None, {"n_estimators": 30}, "accuracy"),
    ("iris", "adaboost", "species", IRIS, None, {"n_estimators": 20, "max_depth": 2}, "accuracy"),
    ("iris", "naive_bayes", "species", IRIS, None, {}, "accuracy"),
    ("iris", "mlp", "species", IRIS, None, {"hidden_layers": "32", "max_iter": 500}, "accuracy"),
    ("mtcars", "linear_model", "mpg", ["wt", "hp", "cyl"], None, {"penalty": "ridge"}, "r2"),
    ("mtcars", "linear_model", "mpg", ["wt", "hp", "cyl"], None, {"penalty": "none"}, "r2"),
    ("mtcars", "extra_trees", "mpg", ["wt", "hp", "cyl"], None, FAST, "r2"),
    ("mtcars", "gradient_boosting", "mpg", ["wt", "hp", "cyl"], None, {"n_estimators": 50, "min_samples_leaf": 2}, "r2"),
    ("california_housing", "linear_model", "median_house_value", HOUSING, None, {"penalty": "lasso", "alpha": 0.01}, "r2"),
    ("california_housing", "mlp", "median_house_value", HOUSING, None, {"hidden_layers": "64", "max_iter": 100}, "r2"),
]


def _load(example: str) -> str:
    r = client.post(f"/api/examples/{example}")
    assert r.status_code == 200, r.text
    return r.json()["profile"]["dataset"]["id"]


def test_health_and_registry():
    assert client.get("/api/health").json()["status"] == "ok"
    parts = client.get("/api/registry").json()["parts"]
    assert {p["id"] for p in parts} == {"statistics", "machine_learning", "neural_network", "unsupervised", "reduction", "feature", "timeseries", "demand", "recommend", "survival"}
    assert sum(len(p["algorithms"]) for p in parts) == 64


def test_profile_titanic():
    body = client.post("/api/examples/titanic").json()
    prof = body["profile"]
    assert prof["n_rows"] == 891 and prof["suggested_target"] == "survived"
    age = next(c for c in prof["columns"] if c["name"] == "age")
    assert age["missing"] == 177 and age["kind"] == "numeric"
    assert body["hermes"]["points"]


@pytest.mark.parametrize("example,algo,target,features,group,hp,metric", CASES,
                         ids=[f"{c[0]}-{c[1]}-{i}" for i, c in enumerate(CASES)])
def test_experiment_python_and_r(example, algo, target, features, group, hp, metric):
    ds_id = _load(example)
    r = client.post("/api/experiments", json={
        "dataset_id": ds_id, "algorithm_id": algo, "target": target, "features": features,
        "group": group, "hyperparams": hp, "test_size": 0.2, "seed": 42,
    })
    assert r.status_code == 200, r.text
    exp = r.json()
    assert exp["status"] == "success", exp["error"] + "\n" + exp["log"]
    assert metric in exp["result"]["metrics"]
    assert exp["hermes"]["points"]

    if RSCRIPT is None:
        pytest.skip("Rscript 없음")
    workdir = EXPERIMENTS_DIR / f"exp_{exp['id']:05d}"
    proc = subprocess.run([RSCRIPT, "experiment.R"], cwd=workdir, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=300)
    assert proc.returncode == 0, f"R 코드 실행 실패\n{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}"

    # [R로 실행해 비교]: 같은 테스트 행으로 R을 실행하고 Python 결과와 비교
    rr = client.post(f"/api/experiments/{exp['id']}/r")
    assert rr.status_code == 200, rr.text
    r_run = rr.json()
    assert r_run["status"] == "success", f"{r_run['error']}\n{r_run['log'][-3000:]}"
    cmp_ = r_run["comparison"]
    assert cmp_["same_split"], cmp_["n"]
    assert {m["key"] for m in cmp_["metrics"]} >= set(exp["result"]["metrics"])
    assert all(m["r"] is not None or m["python"] is None for m in cmp_["metrics"]), cmp_["metrics"]  # 단측 CI의 -inf는 양쪽 다 None
    if exp["part"] == "statistics":  # 통계 모델은 같은 데이터면 결과가 같아야 한다
        assert cmp_["verdict"]["level"] == "match", cmp_
        if algo in ("ols", "logit"):
            assert cmp_["coefficients"] and all(c["r"] is not None for c in cmp_["coefficients"])
    assert client.get(f"/api/experiments/{exp['id']}").json()["r_run"]["status"] == "success"


def test_sane_metrics():
    ds = _load("iris")
    exp = client.post("/api/experiments", json={
        "dataset_id": ds, "algorithm_id": "random_forest", "target": "species", "features": IRIS,
        "hyperparams": FAST}).json()
    assert exp["result"]["metrics"]["accuracy"] > 0.85
    assert exp["result"]["plots"]["confusion_matrix"]["labels"] == ["setosa", "versicolor", "virginica"]


@pytest.mark.parametrize("payload,msg", [
    ({"algorithm_id": "logit", "target": "species", "features": IRIS}, "클래스가 2개"),
    ({"algorithm_id": "ols", "target": "species", "features": IRIS}, "회귀"),
    ({"algorithm_id": "random_forest", "target": "species", "features": [], }, "피처"),
    ({"algorithm_id": "random_forest", "target": "species", "features": IRIS,
      "hyperparams": {"n_estimators": 5}}, "이상"),
])
def test_validation_errors(payload, msg):
    ds = _load("iris")
    r = client.post("/api/experiments", json={"dataset_id": ds, **payload})
    assert r.status_code == 400 and msg in r.json()["detail"], r.text


def test_ttest_group_must_have_two_levels():
    ds = _load("mtcars")
    r = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "ttest", "target": "mpg",
                                              "group": "cyl"})
    assert r.status_code == 400 and "2개" in r.json()["detail"]
    r = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "mannwhitney", "target": "mpg", "group": "gear"})
    assert r.status_code == 400 and "정확히 2개" in r.json()["detail"]
    r = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "anova", "target": "mpg", "group": "carb"})
    assert r.status_code == 400 and "2개 이상 필요" in r.json()["detail"]  # carb=6, 8은 1대씩


def test_anova_posthoc_and_hermes():
    ds = _load("mtcars")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "anova", "target": "mpg", "group": "cyl"}).json()
    t = exp["result"]["test"]
    assert exp["status"] == "success" and t["reject"] and len(t["posthoc"]) == 3
    assert any("Tukey" in p for p in exp["hermes"]["points"])
    assert exp["result"]["metrics"]["eta_squared"] > 0.7


def test_upload_cp949_semicolon(tmp_path):
    p = tmp_path / "한글데이터.csv"
    rows = ["지역;매출;광고비"] + [f"{'서울' if i % 2 else '부산'};{100 + i * 3};{i}" for i in range(40)]
    p.write_bytes("\n".join(rows).encode("cp949"))
    with p.open("rb") as f:
        r = client.post("/api/datasets", files={"file": ("한글데이터.csv", f, "text/csv")})
    assert r.status_code == 200, r.text
    ds = r.json()["profile"]["dataset"]
    assert ds["encoding"] == "cp949" and ds["sep"] == ";" and ds["file_name"] == "data.csv"
    exp = client.post("/api/experiments", json={"dataset_id": ds["id"], "algorithm_id": "ols", "target": "매출",
                                                "features": ["지역", "광고비"]}).json()
    assert exp["status"] == "success", exp["log"]
    assert exp["result"]["metrics"]["r2"] > 0.9
    if RSCRIPT:
        workdir = EXPERIMENTS_DIR / f"exp_{exp['id']:05d}"
        proc = subprocess.run([RSCRIPT, "experiment.R"], cwd=workdir, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=120)
        assert proc.returncode == 0, proc.stderr[-2000:]


def test_code_download_and_history():
    ds = _load("titanic")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "decision_tree",
                                                "target": "survived", "features": TITANIC}).json()
    py = client.get(f"/api/experiments/{exp['id']}/code/python")
    assert py.status_code == 200 and "DecisionTreeClassifier" in py.text
    rr = client.get(f"/api/experiments/{exp['id']}/code/r")
    assert "rpart(" in rr.text
    hist = client.get("/api/experiments", params={"dataset_id": ds}).json()
    assert hist[0]["id"] == exp["id"] and "accuracy" in hist[0]["metrics"]


# ---------------------------------------------------------------- 코드 리뷰에서 나온 경계 사례
def _upload(tmp_path, name, text, enc="utf-8"):
    p = tmp_path / name
    p.write_bytes(text.encode(enc))
    with p.open("rb") as f:
        r = client.post("/api/datasets", files={"file": (name, f, "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()


def test_large_utf8_korean_sniff(tmp_path):
    # 64KB 경계에서 한글 문자가 잘려도 UTF-8로 감지해야 한다
    rows = ["이름,점수"] + [f"홍길동{i},{i % 50}" for i in range(6000)]
    body = _upload(tmp_path, "big.csv", "\n".join(rows))
    assert body["profile"]["dataset"]["encoding"] == "utf-8-sig"


def test_inf_column_profile(tmp_path):
    rows = ["a,b,y"] + [f"{'inf' if i == 3 else i},{i * 2},{i % 2}" for i in range(30)]
    body = _upload(tmp_path, "inf.csv", "\n".join(rows))
    col = next(c for c in body["profile"]["columns"] if c["name"] == "a")
    assert col["stats"]["max"] == 29  # inf 제외


def test_singleton_group_rejected(tmp_path):
    # 그룹 하나에 1행뿐이면 분산을 구할 수 없으므로 실행 전에 막는다
    rows = ["v,g"] + [f"{i},A" for i in range(20)] + ["5,B"]
    ds = _upload(tmp_path, "nan.csv", "\n".join(rows))["profile"]["dataset"]
    r = client.post("/api/experiments", json={"dataset_id": ds["id"], "algorithm_id": "ttest", "target": "v", "group": "g"})
    assert r.status_code == 400 and "'B'의 값이 1개뿐" in r.json()["detail"], r.text


def test_singleton_class_rejected(tmp_path):
    rows = ["x,y"] + [f"{i},{'a' if i % 2 else 'b'}" for i in range(30)] + ["99,c"]
    ds = _upload(tmp_path, "rare.csv", "\n".join(rows))["profile"]["dataset"]
    r = client.post("/api/experiments", json={"dataset_id": ds["id"], "algorithm_id": "xgboost", "target": "y",
                                              "features": ["x"]})
    assert r.status_code == 400 and "1개뿐인 클래스" in r.json()["detail"]


def test_weird_column_names_python_and_r(tmp_path):
    # 따옴표·백틱·공백·줄바꿈이 섞인 열 이름도 안전하게 코드가 생성·실행되어야 한다
    header = '"it`s x","say ""hi""","tar\nget"'
    rows = [header] + [f"{i},{'p' if i % 3 else 'q'},{i * 1.5 + (i % 4)}" for i in range(40)]
    ds = _upload(tmp_path, "weird.csv", "\n".join(rows))["profile"]["dataset"]
    exp = client.post("/api/experiments", json={"dataset_id": ds["id"], "algorithm_id": "ols", "target": "tar\nget",
                                                "features": ["it`s x", 'say "hi"']}).json()
    assert exp["status"] == "success", exp["log"]
    assert "\nget" not in exp["code_python"].split("import")[0].replace("tar\nget", "")  # 헤더 주석에 줄바꿈 없음
    if RSCRIPT:
        workdir = EXPERIMENTS_DIR / f"exp_{exp['id']:05d}"
        proc = subprocess.run([RSCRIPT, "experiment.R"], cwd=workdir, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=120)
        assert proc.returncode == 0, proc.stderr[-2000:]


def test_bad_numeric_payload():
    ds = _load("iris")
    r = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "decision_tree", "target": "species",
                                              "features": IRIS, "seed": "abc"})
    assert r.status_code == 400


def test_sources_saved_by_date(tmp_path):
    from datetime import date
    from pathlib import Path

    from app.config import PY_SOURCE_DIR, R_SOURCE_DIR
    ds = _load("iris")
    spec = {"dataset_id": ds, "algorithm_id": "decision_tree", "target": "species", "features": IRIS}
    a = client.post("/api/experiments", json=spec).json()
    b = client.post("/api/experiments", json=spec).json()
    day = date.today().isoformat()
    pa, pb = Path(a["saved_files"]["python"]), Path(b["saved_files"]["python"])
    assert pa.parent == PY_SOURCE_DIR / day and pa.name.startswith("decision_tree_iris")
    assert pa != pb and pa.read_text(encoding="utf-8") == a["code_python"]  # 같은 날 재실행은 덮어쓰지 않음
    assert Path(a["saved_files"]["r"]).parent == R_SOURCE_DIR / day
    # 업로드 데이터는 원래 파일명(한글 포함)을 사용
    rows = ["x,y"] + [f"{i},{i * 2 + i % 3}" for i in range(30)]
    up = _upload(tmp_path, "매출 데이터.csv", "\n".join(rows))["profile"]["dataset"]
    c = client.post("/api/experiments", json={"dataset_id": up["id"], "algorithm_id": "ols", "target": "y",
                                              "features": ["x"]}).json()
    assert Path(c["saved_files"]["r"]).name == "ols_매출_데이터.R"


# ---------------------------------------------------------------- 헤르메스 대화 (가짜 Claude Code CLI)
def _chat(monkeypatch, tmp_path, mode="ok", **payload):
    import json as _json
    import sys as _sys
    from pathlib import Path

    from app import providers
    log = tmp_path / "claude_log.json"
    monkeypatch.setattr(providers.Claude, "cmd", lambda self: [_sys.executable, str(Path(__file__).with_name("fake_claude.py"))])
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
    r = client.post("/api/assistant/chat", json=payload)
    assert r.status_code == 200, r.text
    events = [_json.loads(x) for x in r.text.splitlines() if x.strip()]
    return events, _json.loads(log.read_text(encoding="utf-8"))


def test_assistant_chat_stream_and_actions(monkeypatch, tmp_path):
    ds = _load("titanic")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "random_forest", "target": "survived",
                                                "features": TITANIC, "hyperparams": FAST}).json()
    current = {"algorithm_id": "random_forest", "task": "classification", "target": "survived",
               "features": TITANIC, "hyperparams": exp["hyperparams"]}
    store.insert_chat(ds, "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "assistant", "이전 답", provider="claude", model="sonnet")
    events, log = _chat(monkeypatch, tmp_path, dataset_id=ds, experiment_id=exp["id"], current=current,
                        message="과적합인가요?", session_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
    kinds = [e["type"] for e in events]
    assert "delta" in kinds and "tool" in kinds and kinds[-1] == "done"
    done = events[-1]
    assert done["session_id"] == "11111111-2222-3333-4444-555555555555"
    assert "hermes-actions" not in done["text"] and "max_depth" in done["text"]
    acts = done["actions"]
    assert [a["type"] for a in acts] == ["set_hyperparams", "set_algorithm", "set_features"]  # 잘못된 3건 제거
    assert acts[0]["hyperparams"] == {"max_depth": 4} and acts[1]["algorithm_id"] == "xgboost"
    # 호출 인자: 도구 제한, 세션 이어가기 / 컨텍스트: 결과 지표 포함, 원본 행·범주 값 미포함
    argv = log["argv"]
    assert "--resume" in argv and argv[argv.index("--tools") + 1] == "WebSearch,WebFetch"
    assert "--strict-mcp-config" in argv
    assert '"roc_auc"' in log["prompt"] and "과적합인가요?" in log["prompt"]
    assert "Braund" not in log["prompt"] and '"male"' not in log["prompt"]


def test_assistant_goal_scenarios(monkeypatch, tmp_path):
    # 목표를 말하면 시나리오·모델 평가가 오고, 실행 전 검증을 통과한 시나리오만 남는다
    ds = _load("titanic")
    events, log = _chat(monkeypatch, tmp_path, mode="goal", dataset_id=ds, current={},
                        message="생존 요인을 알고 싶고 예측도 하고 싶어")
    done = events[-1]
    assert done["type"] == "done" and "hermes-actions" not in done["text"]
    scen = [a for a in done["actions"] if a["type"] == "scenario"]
    assert [s["algorithm_id"] for s in scen] == ["logit", "random_forest", "mannwhitney"]
    assert scen[0]["task"] == "classification" and scen[0]["cv_folds"] == 5 and scen[0]["features"] == ["pclass", "sex", "age"]
    assert scen[2]["task"] == "test" and scen[2]["group"] == "survived" and scen[2]["features"] == []
    adv = {a["algorithm_id"]: a["level"] for a in done["actions"] if a["type"] == "model_advice"}
    assert adv == {"knn": "not_recommended", "logit": "recommended"}
    assert '"group_levels"' in log["prompt"]  # 가설검정의 그룹 수준 범위를 Claude가 알 수 있게
    # 시나리오 그대로 실행하면 성공해야 한다
    s0 = scen[1]
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": s0["algorithm_id"], "target": s0["target"],
                                                "task": s0["task"], "features": s0["features"], "hyperparams": s0["hyperparams"],
                                                "cv_folds": s0["cv_folds"]}).json()
    assert exp["status"] == "success" and exp["hyperparams"]["n_estimators"] == 100


def test_assistant_auth_error_and_validation(monkeypatch, tmp_path):
    ds = _load("iris")
    events, _ = _chat(monkeypatch, tmp_path, mode="auth_error", dataset_id=ds, message="안녕")
    assert events[-1]["type"] == "error" and "/login" in events[-1]["message"]
    assert client.post("/api/assistant/chat", json={"dataset_id": ds, "message": " "}).status_code == 400
    r = client.post("/api/assistant/chat", json={"dataset_id": ds, "message": "hi", "session_id": "x; rm -rf"})
    assert r.status_code == 400


# ---------------------------------------------------------------- 사용성: 대화 기록, 실행 중지, 소스 폴더 CSV
def test_chat_history_saved(monkeypatch, tmp_path):
    ds = _load("titanic")
    current = {"algorithm_id": "random_forest", "task": "classification", "target": "survived", "features": TITANIC,
               "hyperparams": {"n_estimators": 300}}
    events, _ = _chat(monkeypatch, tmp_path, dataset_id=ds, message="첫 질문", current=current)
    done = events[-1]
    hist = client.get("/api/assistant/history", params={"dataset_id": ds}).json()
    assert hist["session_id"] == done["session_id"]
    assert [m["role"] for m in hist["messages"][-2:]] == ["user", "assistant"]
    last = hist["messages"][-1]
    assert last["id"] == done["message_id"] and last["tools"] and len(last["actions"]) == 3
    client.post("/api/assistant/applied", json={"message_id": last["id"], "index": 1})
    again = client.get("/api/assistant/history", params={"dataset_id": ds}).json()["messages"][-1]
    assert again["applied"] == [False, True, False]


def test_cancel_running_experiment(tmp_path):
    import threading as _th
    import time as _t

    out = {}
    data = tmp_path / "d.csv"
    data.write_text("a\n1\n", encoding="utf-8")
    th = _th.Thread(target=lambda: out.setdefault("r", runner.run_python("import time\ntime.sleep(60)\n", tmp_path / "w",
                                                                         data, "d.csv")))
    th.start()
    for _ in range(50):
        if runner.cancel():
            break
        _t.sleep(0.1)
    th.join(timeout=20)
    assert out["r"].cancelled and not out["r"].ok
    assert client.post("/api/experiments/cancel").json() == {"cancelled": False}  # 실행 중인 것 없음


def test_sources_include_csv(tmp_path):
    from pathlib import Path

    rows = ["x,y"] + [f"{i},{i * 3 + i % 2}" for i in range(30)]
    a = _upload(tmp_path, "첫번째.csv", "\n".join(rows))["profile"]["dataset"]
    rows2 = ["x,y"] + [f"{i},{i * 5 - i % 3}" for i in range(30)]
    b = _upload(tmp_path, "두번째.csv", "\n".join(rows2))["profile"]["dataset"]
    ea = client.post("/api/experiments", json={"dataset_id": a["id"], "algorithm_id": "ols", "target": "y", "features": ["x"]}).json()
    eb = client.post("/api/experiments", json={"dataset_id": b["id"], "algorithm_id": "ols", "target": "y", "features": ["x"]}).json()
    fa, fb = ea["saved_files"], eb["saved_files"]
    assert Path(fa["data_python"]).parent == Path(fa["python"]).parent
    assert a["file_name"] == b["file_name"] == "data.csv"
    if True:  # 같은 이름의 다른 데이터 → 덮어쓰지 않고 이름을 바꿔 소스에도 반영
        assert fa["data_python"] != fb["data_python"]
        assert Path(fb["data_python"]).name in Path(fb["python"]).read_text(encoding="utf-8")
    # 저장된 폴더에서 바로 실행 가능해야 한다
    import subprocess as _sp, sys as _sys
    p = _sp.run([_sys.executable, Path(fb["python"]).name], cwd=Path(fb["python"]).parent, capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=120, env={**os.environ, "MPLBACKEND": "Agg"})
    assert p.returncode == 0, p.stderr[-1500:]


def test_settings_source_dir(tmp_path):
    from pathlib import Path

    s = client.get("/api/settings").json()
    assert s["save_csv"] is True and s["effective_source_dir"] == s["default_source_dir"]
    target = tmp_path / "내 분석" / "Hermes"
    r = client.put("/api/settings", json={"source_dir": str(target), "save_csv": False})
    assert r.status_code == 200 and r.json()["effective_source_dir"] == str(target)
    assert client.put("/api/settings", json={"source_dir": r"relative\path"}).status_code == 400
    try:
        ds = _load("iris")
        e = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "decision_tree", "target": "species",
                                                  "features": IRIS}).json()
        assert Path(e["saved_files"]["python"]).is_relative_to(target / "python")
        assert "data_python" not in e["saved_files"]  # CSV 저장 끔
    finally:
        back = client.put("/api/settings", json={"source_dir": "", "save_csv": True}).json()
        assert back["source_dir"] is None


def test_pick_folder(monkeypatch, tmp_path):
    """폴더 선택 창 — 실제 창 대신 고른 경로를 출력하는 스크립트로 바꿔 끼운다."""
    from app import settings

    chosen = tmp_path / "고른 폴더"
    monkeypatch.setattr(settings, "_PICKER", f"import sys; sys.stdout.write({str(chosen.as_posix())!r})")
    r = client.post("/api/settings/pick-folder", json={"initial": str(tmp_path)})
    assert r.status_code == 200 and r.json()["path"] == str(chosen)

    monkeypatch.setattr(settings, "_PICKER", "pass")  # 취소
    assert client.post("/api/settings/pick-folder", json={}).json()["path"] is None

    monkeypatch.setattr(settings, "_PICKER", "raise SystemExit(3)")  # 창을 못 띄움
    r = client.post("/api/settings/pick-folder", json={})
    assert r.status_code == 400 and "직접 입력" in r.json()["detail"]


def test_r_compare_errors_and_old_experiment(monkeypatch):
    from app import rcompare

    ds = _load("mtcars")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "ols", "target": "mpg",
                                                "features": ["wt", "hp"], "hyperparams": {}}).json()
    # R이 없을 때: 설치 안내
    monkeypatch.setattr(runner, "find_rscript", lambda: None)
    r = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert r["status"] == "error" and "R이 설치되어 있지 않습니다" in r["error"]
    monkeypatch.undo()

    # 패키지가 없을 때의 오류 문구
    msg = runner._r_error("Error in library(ranger) : there is no package called ‘ranger’\nExecution halted")
    assert "install.packages(\"ranger\")" in msg

    # 계수 이름 맞추기
    assert rcompare.norm_term("const") == rcompare.norm_term("(Intercept)")
    assert rcompare.norm_term("sex_male") == rcompare.norm_term("sexmale")
    assert rcompare.norm_term("`my col`") == rcompare.norm_term("my col")

    if RSCRIPT is None:
        pytest.skip("Rscript 없음")
    # 테스트 행 기록이 없는 이전 실험: R 자체 분할로 비교하고 그 사실을 알린다
    (EXPERIMENTS_DIR / f"exp_{exp['id']:05d}" / "test_rows.txt").unlink()
    r = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert r["status"] == "success" and r["comparison"]["same_split"] is False
    assert any("자체 난수" in p for p in r["comparison"]["verdict"]["points"])

    # 실험이 실패한 경우
    bad = client.post("/api/experiments/999999/r")
    assert bad.status_code == 404


CV_CASES = [
    ("titanic", "decision_tree", "survived", TITANIC, {"max_depth": 4}),
    ("titanic", "random_forest", "survived", TITANIC, FAST),
    ("titanic", "xgboost", "survived", TITANIC, FAST),
    ("titanic", "logit", "survived", TITANIC, {}),
    ("iris", "xgboost", "species", IRIS, FAST),
    ("california_housing", "ols", "median_house_value", HOUSING, {}),
    ("california_housing", "decision_tree", "median_house_value", HOUSING, {"max_depth": 6}),
]


@pytest.mark.parametrize("example,algo,target,features,hp", CV_CASES, ids=[f"{c[0]}-{c[1]}" for c in CV_CASES])
def test_cross_validation_python_and_r(example, algo, target, features, hp):
    ds = _load(example)
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": target,
                                                "features": features, "hyperparams": hp, "cv_folds": 5}).json()
    assert exp["status"] == "success", exp["error"] + "\n" + exp["log"][-3000:]
    assert exp["cv_folds"] == 5
    cv = exp["result"]["cv"]
    assert cv["folds"] == 5 and len(cv["scores"]) == 5
    assert set(cv["mean"]) == set(exp["result"]["metrics"])
    assert any("교차검증" in p for p in exp["hermes"]["points"])
    assert "교차검증" in exp["code_python"] and "교차검증" in exp["code_r"]

    if RSCRIPT is None:
        pytest.skip("Rscript 없음")
    workdir = EXPERIMENTS_DIR / f"exp_{exp['id']:05d}"  # 저장된 R 코드는 혼자서도 실행되어야 한다
    proc = subprocess.run([RSCRIPT, "experiment.R"], cwd=workdir, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:]
    r = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert r["status"] == "success", f"{r['error']}\n{r['log'][-3000:]}"
    rows = r["comparison"]["cv"]
    assert len(rows) == len(cv["mean"]) and all(x["r"] is not None for x in rows)
    if exp["part"] == "statistics":  # 같은 조각이면 통계 모델 CV 평균도 같아야 한다
        assert r["comparison"]["verdict"]["level"] == "match", rows


def test_cross_validation_validation():
    ds = _load("iris")
    base = {"dataset_id": ds, "algorithm_id": "decision_tree", "target": "species", "features": IRIS}
    assert client.post("/api/experiments/preview", json={**base, "cv_folds": 2}).status_code == 400
    assert client.post("/api/experiments/preview", json={**base, "cv_folds": 11}).status_code == 400
    code = client.post("/api/experiments/preview", json={**base, "cv_folds": 0}).json()["code"]
    assert "교차검증" not in code["python"] and "교차검증" not in code["r"]
    # 가설검정은 교차검증 대상이 아님 (조용히 끔)
    mt = _load("mtcars")
    code = client.post("/api/experiments/preview", json={"dataset_id": mt, "algorithm_id": "ttest", "target": "mpg",
                                                         "group": "am", "cv_folds": 5}).json()["code"]
    assert "교차검증" not in code["python"]


def test_cross_validation_rare_class(tmp_path):
    rows = "x,y\n" + "\n".join(f"{i},{'a' if i < 20 else 'b' if i < 37 else 'c'}" for i in range(40))
    ds = _upload(tmp_path, "rare.csv", rows)["profile"]["dataset"]["id"]
    r = client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": "decision_tree", "target": "y",
                                                       "task": "classification", "features": ["x"], "cv_folds": 5})
    assert r.status_code == 400 and "'c' 클래스는 3개" in r.json()["detail"]


def test_run_progress_python_and_r():
    import threading
    import time

    ds = _load("california_housing")
    body = {"dataset_id": ds, "algorithm_id": "random_forest", "target": "median_house_value", "features": HOUSING,
            "hyperparams": {"n_estimators": 60}, "cv_folds": 3}
    box = {}

    def watch(key, stop):
        seen = []
        while not stop.is_set():
            p = client.get("/api/run/progress").json()
            if p["running"] and (not seen or seen[-1] != (p["pct"], p["step"])):
                seen.append((p["pct"], p["step"]))
            time.sleep(0.05)
        box[key] = seen

    for key, call in (("python", lambda: client.post("/api/experiments", json=body).json()),
                      ("r", lambda: client.post(f"/api/experiments/{box['exp']['id']}/r").json())):
        if key == "r" and RSCRIPT is None:
            break
        stop = threading.Event()
        t = threading.Thread(target=watch, args=(key, stop))
        t.start()
        res = call()
        stop.set()
        t.join()
        assert res["status"] == "success", res.get("error")
        if key == "python":
            box["exp"] = res
        steps = [s for _, s in box[key]]
        pcts = [p for p, _ in box[key]]
        assert any("교차검증" in s for s in steps), box[key]
        assert pcts == sorted(pcts), box[key]  # 진행률은 뒤로 가지 않는다
    assert client.get("/api/run/progress").json() == {"running": False}


# ---------------------------------------------------------------- 하이퍼파라미터 자동 탐색
@pytest.mark.parametrize("example,algo,target,features", [
    ("titanic", "decision_tree", "survived", TITANIC),
    ("iris", "knn", "species", IRIS),
    ("mtcars", "svm", "mpg", ["wt", "hp", "cyl"]),
    ("iris", "linear_model", "species", IRIS),
    ("mtcars", "linear_model", "mpg", ["wt", "hp", "cyl"]),
    ("titanic", "naive_bayes", "survived", TITANIC),
])
def test_tuning_then_run(example, algo, target, features):
    ds = _load(example)
    r = client.post("/api/experiments/tune", json={"dataset_id": ds, "algorithm_id": algo, "target": target,
                                                   "features": features, "n_iter": 10})
    assert r.status_code == 200, r.text
    exp = r.json()
    t = exp["tuning"]
    assert exp["status"] == "success" and t["n_candidates"] >= 2
    assert t["trials"][0]["mean"] == t["best"] >= t["current"]  # 현재 설정도 후보 1번이므로 최적은 그 이상
    assert sum(x["current"] for x in t["trials"]) == 1
    assert exp["hyperparams"] == t["best_params"]  # 최적값으로 실행한 실험
    assert t["scoring"] == {"titanic": "roc_auc", "iris": "accuracy", "mtcars": "r2"}[example]
    assert "make_estimator" in t["code"] and "X_test" not in t["code"].split("# 4. 하이퍼파라미터 자동 탐색")[1]
    assert any("자동 탐색" in p for p in exp["hermes"]["points"])
    hist = client.get(f"/api/experiments?dataset_id={ds}").json()
    assert next(h for h in hist if h["id"] == exp["id"])["tuned"]
    if RSCRIPT is not None:  # 최적값으로 만든 실험도 R 비교가 된다
        rr = client.post(f"/api/experiments/{exp['id']}/r").json()
        assert rr["status"] == "success", rr["error"]


def test_tuning_validation():
    ds = _load("titanic")
    base = {"dataset_id": ds, "target": "survived", "features": TITANIC}
    r = client.post("/api/experiments/tune", json={**base, "algorithm_id": "logit", "n_iter": 10})
    assert r.status_code == 400 and "머신러닝" in r.json()["detail"]
    r = client.post("/api/experiments/tune", json={**base, "algorithm_id": "random_forest", "n_iter": 7})
    assert r.status_code == 400 and "조합 수" in r.json()["detail"]
    from app import codegen
    spec = codegen.build_spec({**base, "algorithm_id": "decision_tree"})
    assert "criterion" in codegen.search_space(spec)
    spec = codegen.build_spec({"dataset_id": _load("mtcars"), "algorithm_id": "decision_tree", "target": "mpg", "features": ["wt"]})
    assert "criterion" not in codegen.search_space(spec)  # 회귀에는 쓰이지 않는 파라미터는 탐색하지 않음


@pytest.mark.parametrize("method,extra", [
    ("grid", {"algorithm_id": "knn"}), ("halving", {}), ("sobol", {}), ("tpe", {"prune": True}), ("cmaes", {}),
    ("tpe", {"scoring": "average_precision"}),
])
def test_tuning_methods(method, extra):
    ds = _load("titanic")
    r = client.post("/api/experiments/tune", json={"dataset_id": ds, "algorithm_id": "decision_tree", "target": "survived",
                                                   "features": TITANIC, "n_iter": 10, "method": method, **extra})
    assert r.status_code == 200, r.text
    exp = r.json()
    t = exp["tuning"]
    assert exp["status"] == "success" and t["method"] == method and t["scoring"] == extra.get("scoring", "roc_auc")
    assert t["trials"][0]["mean"] == t["best"] and exp["hyperparams"] == t["best_params"]
    assert len(t["history"]) == t["n_candidates"] and [h["order"] for h in t["history"]] == list(range(1, t["n_candidates"] + 1))
    assert sum(x["current"] for x in t["trials"]) == 1
    if t["current"] is not None:
        assert t["best"] >= t["current"]
    if method == "grid":
        from app import codegen
        n_grid = 1
        for v in codegen.search_space(codegen.build_spec({"dataset_id": ds, "algorithm_id": "knn", "target": "survived", "features": TITANIC})).values():
            n_grid *= len(v)
        assert t["n_candidates"] in (n_grid, n_grid + 1)  # 격자 전부 (+ 격자 밖 현재 설정)
    if method == "halving":
        stages = {h["stage"] for h in t["history"]}
        assert len(stages) >= 2 and t["n_candidates"] > 20 and all(x["survived"] for x in t["trials"][:1])
    if method in ("sobol", "tpe", "cmaes"):
        assert t["space"]["max_depth"]["kind"] == "int" and not t["space"]["max_depth"]["log"] and t["space"]["min_samples_split"]["log"]
        assert "optuna" in t["code"]
    if extra.get("prune"):
        assert t["prune"] is True and "HyperbandPruner" in t["code"]
    assert t["importance"] is None or abs(sum(t["importance"].values()) - 1) < 0.01
    assert any("자동 탐색(" in p for p in exp["hermes"]["points"])


def test_tuning_method_validation():
    ds = _load("titanic")
    base = {"dataset_id": ds, "target": "survived", "features": TITANIC, "n_iter": 10}
    r = client.post("/api/experiments/tune", json={**base, "algorithm_id": "random_forest", "method": "bogus"})
    assert r.status_code == 400 and "탐색 방식" in r.json()["detail"]
    r = client.post("/api/experiments/tune", json={**base, "algorithm_id": "random_forest", "scoring": "r2"})
    assert r.status_code == 400 and "탐색 기준" in r.json()["detail"]
    r = client.post("/api/experiments/tune", json={**base, "algorithm_id": "xgboost", "method": "grid"})
    assert r.status_code == 400 and "격자" in r.json()["detail"]
    r = client.post("/api/experiments/tune", json={**base, "algorithm_id": "random_forest", "method": 3})
    assert r.status_code == 400
    from app import codegen
    spec = codegen.build_spec({**base, "algorithm_id": "xgboost", "hyperparams": {"learning_rate": 0.3}})
    sp = codegen.tune_space(spec, codegen.search_space(spec))
    assert sp["learning_rate"] == {"kind": "float", "low": 0.01, "high": 0.3, "log": True}  # 지금 값이 목록 밖이면 범위를 넓힘
    assert sp["subsample"]["log"] is False and sp["subsample"]["high"] == 1.0
    spec = codegen.build_spec({**base, "algorithm_id": "random_forest"})
    sp = codegen.tune_space(spec, codegen.search_space(spec))
    assert sp["max_depth"]["kind"] == "cat" and 0 in sp["max_depth"]["choices"]  # 0 = 제한 없음은 범위로 바꾸지 않음
    assert sp["max_features"]["kind"] == "cat"
    spec = codegen.build_spec({**base, "algorithm_id": "svm"})
    sp = codegen.tune_space(spec, codegen.search_space(spec))
    assert sp["gamma"]["kind"] == "cat" and 0.0 in sp["gamma"]["choices"]  # 0 = 자동(1/피처 수)은 연속 범위의 바닥이 아님


def test_tuning_search_override_dedupe_and_halving_current():
    ds = _load("titanic")
    base = {"dataset_id": ds, "algorithm_id": "random_forest", "target": "survived", "features": TITANIC,
            "hyperparams": {"n_estimators": 20, "max_depth": 1, "min_samples_leaf": 1, "max_features": "sqrt"}}
    # 후보 목록 고치기: 고친 하이퍼파라미터는 그 값들 중에서만 (첫 시험 = 현재 설정은 예외)
    e = client.post("/api/experiments/tune", json={**base, "method": "random", "n_iter": 10,
                                                   "search_override": {"max_depth": [2, 3], "max_features": ["sqrt", "log2"]}}).json()
    assert e["status"] == "success", e["error"]
    t = e["tuning"]
    assert t["search"]["max_depth"] == [2, 3] and t["search"]["max_features"] == ["sqrt", "log2"]
    assert all(x["params"]["max_depth"] in (1, 2, 3) for x in t["trials"])
    # 범위 고치기 (Optuna) + 같은 조합 다시 뽑으면 다시 학습하지 않음 (정수 2개 × 2개 = 4조합뿐)
    e = client.post("/api/experiments/tune", json={**base, "method": "tpe", "n_iter": 10, "search_override": {
        "max_depth": [2, 3], "min_samples_leaf": [1, 5], "n_estimators": {"low": 20, "high": 21}, "max_features": ["sqrt", "log2"]}}).json()
    assert e["status"] == "success", e["error"]
    t = e["tuning"]
    assert t["space"]["n_estimators"] == {"kind": "int", "low": 20, "high": 21, "log": False}
    keys = [repr(sorted(x["params"].items())) for x in t["trials"]]
    assert len(keys) == len(set(keys)) and len(keys) < 11  # 중복 없이, 조합 수(2·2·2·2 + 현재)보다 많지 않음
    # 잘못된 범위는 실행 전에 거절
    for bad, msg in [({"max_depth": [3]}, "2개 이상"), ({"bogus": [1, 2]}, "탐색할 수 있는"), ({"max_depth": [2, -5]}, "max_depth"),
                     ({"max_depth": {"low": 1, "high": 5}}, "범위 탐색 방식")]:
        r = client.post("/api/experiments/tune", json={**base, "method": "random", "n_iter": 10, "search_override": bad})
        assert r.status_code == 400 and msg in r.json()["detail"], (bad, r.text)
    for bad, msg in [({"max_depth": {"low": 0, "high": 20}}, "후보 목록으로"), ({"max_depth": [2, True]}, "숫자만"), ({"max_depth": [2.5, 3]}, "정수만"),
                     ({"max_depth": list(range(1, 60))}, "50개까지")]:
        r = client.post("/api/experiments/tune", json={**base, "method": "tpe", "n_iter": 10, "search_override": bad})
        assert r.status_code == 400 and msg in r.json()["detail"], (bad, r.text)
    # 현재 값(0)이 사용자 범위 밖 + 로그 눈금이어도 실패하지 않음: 범위를 현재 값까지 넓히고 로그를 끔
    e = client.post("/api/experiments/tune", json={"dataset_id": ds, "algorithm_id": "lightgbm", "target": "survived", "features": TITANIC,
                                                   "hyperparams": {"n_estimators": 30, "reg_lambda": 0}, "method": "tpe", "n_iter": 10,
                                                   "search_override": {"reg_lambda": {"low": 0.01, "high": 10}}}).json()
    assert e["status"] == "success", e["error"]
    assert e["tuning"]["space"]["reg_lambda"] == {"kind": "float", "low": 0.0, "high": 10.0, "log": False}
    # Halving: 현재 설정(나무 깊이 1, 20그루)이 앞 단계에서 탈락해도 마지막 단계 행 수로 따로 평가해 비교
    e = client.post("/api/experiments/tune", json={**base, "method": "halving", "n_iter": 10}).json()
    assert e["status"] == "success", e["error"]
    t = e["tuning"]
    cur = next(x for x in t["trials"] if x["current"])
    assert t["current"] is not None and cur["survived"]
    assert cur.get("rechecked"), cur  # 깊이 1 · 20그루는 첫 단계에서 탈락 (시드 고정)
    if cur.get("rechecked"):
        assert "따로 끝까지 평가" in t["halving_note"] and cur["n_rows"] == max(x["n_rows"] for x in t["trials"])


@pytest.mark.skipif(RSCRIPT is None, reason="R 없음")
def test_tuning_rerun_in_r():
    ds = _load("titanic")
    e = client.post("/api/experiments/tune", json={"dataset_id": ds, "algorithm_id": "linear_model", "target": "survived", "features": TITANIC,
                                                   "method": "random", "n_iter": 10, "impute": "knn", "missing_flag": True}).json()
    assert e["status"] == "success", e["error"]
    code_r = e["tuning"]["code_r"]
    assert "CANDIDATES <- list(" in code_r and "HERMES_CV_FOLDS" in code_r and code_r.count("  function() {") == len(codegen.r_tune_candidates(e["tuning"]))
    r = client.post(f"/api/experiments/{e['id']}/r/tune")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["status"] == "success", (out["error"], out["log"][-3000:])
    assert out["same_folds"] and out["rows"] and any(x["current"] for x in out["rows"])
    both = [x for x in out["rows"] if x["r"] is not None]
    assert len(both) == len(out["rows"])  # 로지스틱 후보 모두 R에서도 학습됨 (elasticnet 수렴 포함)
    assert all(abs(x["python"] - x["r"]) < 0.02 for x in both), out["rows"]  # 같은 조각 · 같은 대체 규칙 → 거의 같은 점수
    assert out["same_best"] is not None and out["spearman"] is not None
    assert out["r_ignored"] == [] and len(out["r_same_as"]) == len(out["rows"])  # glmnet은 탐색한 값을 모두 씀
    # 결과는 실험의 탐색 기록에 저장
    assert client.get(f"/api/experiments/{e['id']}").json()["tuning"]["r"]["status"] == "success"
    # 탐색 없이 실행한 실험은 거절
    plain = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "linear_model", "target": "survived", "features": TITANIC}).json()
    assert client.post(f"/api/experiments/{plain['id']}/r/tune").status_code == 400


def test_r_tune_ignored_hyperparams():
    """값을 바꿔도 R 모델 코드가 같은 하이퍼파라미터를 찾고, R에서 같은 모델이 되는 후보를 묶는다."""
    ds = _load("titanic")
    spec = codegen.build_spec({"dataset_id": ds, "algorithm_id": "mlp", "target": "survived", "features": TITANIC, "hyperparams": {}})
    cands = [{"params": {"hidden_layers": "32", "learning_rate_init": 0.001}},
             {"params": {"hidden_layers": "32", "learning_rate_init": 0.01}},  # 학습률만 다름 → R(nnet)에서는 후보 1과 같은 모델
             {"params": {"hidden_layers": "64", "learning_rate_init": 0.001}}]
    out = codegen.r_tune_ignored(spec, cands)
    assert [g["key"] for g in out["r_ignored"]] == ["learning_rate_init"] and out["r_same_as"] == [None, 0, None]
    spec = codegen.build_spec({"dataset_id": ds, "algorithm_id": "random_forest", "target": "survived", "features": TITANIC, "hyperparams": {}})
    out = codegen.r_tune_ignored(spec, [{"params": {"n_estimators": 100, "max_depth": 5}}, {"params": {"n_estimators": 200, "max_depth": 10}}])
    assert out["r_ignored"] == [] and out["r_same_as"] == [None, None]


def test_tabnet_small_data_warning():
    ds = _load("iris")
    r = client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": "tabnet", "target": "species",
                                                      "features": IRIS, "hyperparams": {}})
    assert r.status_code == 200, r.text
    assert any("TabNet" in w and "150행" in w for w in r.json()["warnings"])
    r = client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": "random_forest", "target": "species",
                                                      "features": IRIS, "hyperparams": {}})
    assert not any("TabNet" in w for w in r.json()["warnings"])


def test_tuning_review_fixes():
    ds = _load("titanic")
    base = {"dataset_id": ds, "target": "survived", "features": TITANIC, "n_iter": 10}
    # 연속 절반 버리기: 첫 단계가 너무 작지 않아 큰 이웃 수도 '학습 실패'로 몰리지 않음
    t = client.post("/api/experiments/tune", json={**base, "algorithm_id": "knn", "method": "halving"}).json()["tuning"]
    assert t["n_failed"] == 0 and min(h["n_rows"] for h in t["history"]) >= 60
    # Optuna: 현재 설정 값은 반올림하지 않고 그대로 평가
    t = client.post("/api/experiments/tune", json={**base, "algorithm_id": "xgboost", "method": "tpe",
                                                   "hyperparams": {"learning_rate": 0.123456}}).json()["tuning"]
    assert next(x for x in t["trials"] if x["current"])["params"]["learning_rate"] == 0.123456


def test_tuning_small_data_failed_candidates_and_plain_run_flag():
    # mtcars 학습 25행·3겹 → 조각 학습 약 16행. 현재 설정 n_neighbors=20은 교차검증에서 실패(NaN)하지만 탐색은 계속된다
    ds = _load("mtcars")
    r = client.post("/api/experiments/tune", json={"dataset_id": ds, "algorithm_id": "knn", "target": "mpg",
                                                   "features": ["wt", "hp", "cyl"], "hyperparams": {"n_neighbors": 20},
                                                   "n_iter": 20})
    assert r.status_code == 200, r.text
    t = r.json()["tuning"]
    assert t["current"] is None and t["n_failed"] >= 1 and t["best"] is not None
    assert t["trials"][0]["mean"] == t["best"] and t["trials"][-1]["mean"] is None  # 실패한 조합은 맨 뒤
    assert all(x["params"]["n_neighbors"] <= 16 for x in t["trials"] if not x["current"])  # 이웃 수 후보 제한
    assert r.json()["hyperparams"]["n_neighbors"] <= 16
    # 일반 실행은 '탐색' 표시가 붙지 않는다
    plain = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "knn", "target": "mpg",
                                                  "features": ["wt", "hp"]}).json()
    hist = client.get(f"/api/experiments?dataset_id={ds}").json()
    assert not next(h for h in hist if h["id"] == plain["id"])["tuned"] and plain.get("tuning") is None


def test_runner_session_blocks_and_cancels():
    from app import runner
    with runner.session():
        assert runner.busy() and runner.cancel() and runner.session_cancelled()
    assert not runner.busy() and not runner.session_cancelled()


def test_migrate_legacy_data_dir(tmp_path, monkeypatch):
    import sqlite3
    from app import config
    monkeypatch.setattr(config.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    legacy, new = tmp_path / "Hermes", tmp_path / "HermesAI"
    (legacy / "datasets" / "up-1").mkdir(parents=True)
    (legacy / "datasets" / "up-1" / "a.csv").write_text("x\n1\n")
    (legacy / "SOUL.md").write_text("다른 프로그램")  # 같은 폴더를 쓰는 다른 프로그램 파일
    con = sqlite3.connect(legacy / "hermes.db")
    con.execute("CREATE TABLE datasets (id TEXT, path TEXT)")
    con.execute("INSERT INTO datasets VALUES ('up-1', ?), ('ex-iris', 'C:/x/iris.csv')",
                (str(legacy / "datasets" / "up-1" / "a.csv"),))
    con.commit()
    con.close()
    sess = config._claude_project_dir(legacy / "assistant")
    sess.mkdir(parents=True)
    (sess / "s1.jsonl").write_text("{}")

    assert config.migrate_legacy(new, legacy) == new
    assert (new / "hermes.db").exists() and (new / "datasets" / "up-1" / "a.csv").exists()
    assert (legacy / "SOUL.md").exists() and not (new / "SOUL.md").exists() and not (legacy / "hermes.db").exists()
    con = sqlite3.connect(new / "hermes.db")
    paths = dict(con.execute("SELECT id, path FROM datasets"))
    con.close()
    assert paths["up-1"] == str(new / "datasets" / "up-1" / "a.csv") and paths["ex-iris"] == "C:/x/iris.csv"
    assert (config._claude_project_dir(new / "assistant") / "s1.jsonl").exists() and (sess / "s1.jsonl").exists()
    assert config.migrate_legacy(new, legacy) == new  # 두 번째 실행은 아무것도 하지 않음


def test_commentary_sections_and_refresh():
    from app import hermes, store
    ds = _load("titanic")
    e = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "random_forest", "target": "survived",
                                              "features": ["pclass", "sex", "age", "fare"],
                                              "hyperparams": {"min_samples_leaf": 5, "max_depth": 10}}).json()
    h = e["hermes"]
    assert h["v"] == hermes.VERSION and "ROC-AUC" in h["headline"] and h["badges"]
    hp = {p["key"]: p for p in h["hyperparams"]}
    assert set(hp) == {"n_estimators", "max_depth", "max_features", "min_samples_leaf"}
    assert hp["min_samples_leaf"]["comment"].startswith("기본값(1)보다 큼") and hp["max_depth"]["comment"].startswith("깊이를 10단계로 제한")
    assert h["why"]["strengths"] and h["limits"] and 1 <= len(h["tries"]) <= 6
    assert sum("XGBoost" in t for t in h["tries"]) == 1  # 같은 비교 제안이 두 번 나오지 않음
    # 예전 형식 해설은 열 때 다시 만들어진다 (재실행 없이 저장된 결과로)
    store.set_hermes(e["id"], {"points": ["옛 해설"], "suggestions": []})
    again = client.get(f"/api/experiments/{e['id']}").json()["hermes"]
    assert again["v"] == hermes.VERSION and again["headline"] == h["headline"]
    assert store.get_experiment(e["id"])["hermes"]["v"] == hermes.VERSION
    # 다시 만들 수 없는 해설(예전 결과 형식)은 기존 해설을 보여 주고, 버전을 찍어 매번 재시도하지 않는다
    store.set_hermes(e["id"], {"points": ["옛 해설"], "suggestions": []})
    with store.connect() as con:
        con.execute("UPDATE experiments SET result = ? WHERE id = ?", ('{"metrics": {}}', e["id"]))
    old = client.get(f"/api/experiments/{e['id']}").json()["hermes"]
    assert old["points"] == ["옛 해설"] and old["v"] == hermes.VERSION and "headline" not in old


def test_provider_parsers(monkeypatch):
    from app import providers
    cx = providers.get("codex").parser()
    evs = [{"type": "thread.started", "thread_id": "01a2-thread-0001"},
           {"type": "item.completed", "item": {"type": "web_search", "action": {"type": "search", "query": "titanic eda"}}},
           {"type": "item.completed", "item": {"type": "agent_message", "text": "첫 문단"}},
           {"type": "item.completed", "item": {"type": "agent_message", "text": "둘째 문단"}},
           {"type": "turn.completed", "usage": {}}]
    out = [x for e in evs for x in cx.feed(e)]
    assert out == [("session", "01a2-thread-0001"), ("tool", "웹 검색: titanic eda"), ("delta", "첫 문단"),
                   ("delta", "\n\n둘째 문단"), ("final", {"ok": True, "text": "", "error": None})]
    assert providers.get("codex").parser().feed({"type": "turn.failed", "error": {"message": "usage limit"}})[0][1]["ok"] is False
    gm = providers.get("gemini").parser()
    su = lambda **k: {"event": "step_update", "step_update": k}  # noqa: E731
    evs = [{"event": "init", "conversation_id": "abcd-1234-efgh", "init": {"tools": []}},
           su(step_index=0, step_type="user_input", state="DONE"),
           su(step_index=1, step_type="agent_response", state="ACTIVE", text_delta="찾아볼게요."),
           su(step_index=2, step_type="tool", state="ACTIVE", tool_name="search_web", tool_info={"parameters": {"query": "xgboost"}}),
           su(step_index=2, step_type="tool", state="DONE", tool_name="search_web", tool_info={"parameters": {"query": "xgboost"}}),
           su(step_index=3, step_type="tool", state="ERROR", tool_name="read_file"),
           su(step_index=4, step_type="agent_response", state="ACTIVE", text_delta="답"),
           su(step_index=4, step_type="agent_response", state="DONE", text_delta="!"),
           {"event": "result", "result": {"status": "SUCCESS", "response": "찾아볼게요.답!"}}]
    out = [x for e in evs for x in gm.feed(e)]
    assert out == [("session", "abcd-1234-efgh"), ("delta", "찾아볼게요."), ("tool", "웹 검색: xgboost"),
                   ("tool", "도구 사용(read_file) — 차단됨"), ("delta", "\n\n답"), ("delta", "!"),
                   ("final", {"ok": True, "text": "", "error": None})]
    bad = providers.get("gemini").parser().feed({"event": "result", "result": {"status": "ERROR", "error": "quota"}})
    assert bad[0][1]["ok"] is False and bad[0][1]["error"] == "quota"
    g = providers.get("gemini")
    monkeypatch.setattr(providers.Gemini, "cmd", lambda self: ["agy"])
    args, _ = g.command("", "992505a4-808e-46c7-8a37-b38903803612", "지침", Path("."))
    assert "--conversation" in args and "--settings" in args
    first = json.loads(g.stdin("질문", "지침", None))
    assert first["event"] == "user" and "지침" in first["message"]["content"] and "질문" in first["message"]["content"]
    assert "지침" not in json.loads(g.stdin("질문", "지침", "sid-12345678"))["message"]["content"]
    deny = g.SETTINGS["permissions"]["deny"]
    assert {"read_file(*)", "write_file(*)", "command(*)", "mcp(*)"} <= set(deny) and g.SETTINGS["allowNonWorkspaceAccess"] is False
    # 사용 한도·로그인 오류는 알아듣기 쉬운 안내로
    assert "사용 한도" in providers.get("gemini").friendly_error("RESOURCE_EXHAUSTED: quota")
    assert "codex login" in providers.get("codex").friendly_error("401 Unauthorized")


def test_assistant_model_select_and_session_switch(monkeypatch, tmp_path):
    from app import assistant, store
    ds = _load("titanic")
    st = client.get("/api/assistant/status").json()
    assert {p["id"] for p in st["providers"]} == {"claude", "codex", "gemini"} and st["provider"] == "claude"
    assert client.post("/api/assistant/model", json={"provider": "nope"}).status_code == 400
    assert client.post("/api/assistant/model", json={"provider": "claude", "model": "gpt-4"}).status_code == 400
    r = client.post("/api/assistant/model", json={"provider": "claude", "model": "opus"}).json()
    assert r["model"] == "opus" and r["label"] == "Claude Opus"
    events, log = _chat(monkeypatch, tmp_path, dataset_id=ds, message="안녕")
    done = next(e for e in events if e["type"] == "done")
    assert done["model_label"] == "Claude Opus" and "--model" in log["argv"] and "opus" in log["argv"]
    assert store.chat_session_provider(done["session_id"]) == "claude"
    hist = client.get(f"/api/assistant/history?dataset_id={ds}").json()
    assert hist["messages"][-1]["model_label"] == "Claude Opus"
    # 다른 제공자가 만든 세션은 이어 가지 않는다 (새 대화로)
    store.insert_chat(ds, "other-provider-session", "assistant", "x", provider="codex", model="")
    r = client.post("/api/assistant/chat", json={"dataset_id": ds, "message": "hi", "session_id": "--dangerously-bypass"})
    assert r.status_code == 400
    _, log2 = _chat(monkeypatch, tmp_path, dataset_id=ds, message="이어서", session_id="other-provider-session")
    assert "--resume" not in log2["argv"]
    client.post("/api/assistant/model", json={"provider": "claude", "model": "sonnet"})
    assistant._status_cache = None


def _predict(exp_id, frame, name="new.csv"):
    import io

    buf = io.BytesIO(frame.to_csv(index=False).encode("utf-8"))
    return client.post(f"/api/experiments/{exp_id}/predict", files={"file": (name, buf, "text/csv")})


@pytest.mark.parametrize("algo,hp", [("random_forest", FAST), ("logit", {"link": "logit"})])
def test_model_export_and_predict_classification(algo, hp):
    import zipfile

    import pandas as pd

    from app import datasets

    ds = _load("titanic")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "survived",
                                                "features": TITANIC, "hyperparams": hp}).json()
    assert exp["status"] == "success" and exp["has_model"] is True
    # 모델 저장: zip 안에 모델·예측 스크립트·설명서
    path = client.post(f"/api/experiments/{exp['id']}/model/export").json()["path"]
    with zipfile.ZipFile(path) as z:
        assert {"model.joblib", "predict.py", "README.txt", "model_info.json"} <= set(z.namelist())
    # 예측: 타겟 없는 새 데이터 (+ 일부 행은 결측)
    df = datasets.read_dataset(store.get_dataset(ds)).head(40).copy()
    new = df.drop(columns=["survived"])
    r = _predict(exp["id"], new)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["n_rows"] == 40 and out["pred_column"] == "예측_survived"
    assert "예측_survived" in out["columns"] and "확률_1" in out["columns"]
    assert sum(out["distribution"].values()) == out["n_predicted"] and "score" not in out
    saved = pd.read_csv(out["path"], encoding="utf-8-sig", dtype=str)
    assert len(saved) == 40 and set(saved["예측_survived"].dropna().astype(str)) <= {"0", "1"}
    # 정답 열이 있으면 성능도 계산
    scored = _predict(exp["id"], df).json()
    assert 0.5 < scored["score"]["accuracy"] <= 1 and scored["score"]["n"] > 0
    # 필요한 열이 빠진 데이터
    r = _predict(exp["id"], new.drop(columns=["fare"]))
    if algo == "logit":
        assert r.status_code == 400 and "fare" in r.json()["detail"]
    else:
        assert r.status_code == 200 and any("fare" in w for w in r.json()["warnings"])


@pytest.mark.parametrize("algo,impute,flag", [("random_forest", "knn", True), ("svm", "iterative", False), ("linear_model", "iterative", True)])
def test_impute_methods_python_r_and_predict(algo, impute, flag):
    from app import datasets

    ds = _load("titanic")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "survived", "features": TITANIC,
                                                "impute": impute, "missing_flag": flag, "cv_folds": 3}).json()
    assert exp["status"] == "success", exp["error"]
    assert exp["impute"] == impute + ("+flag" if flag else "")
    code = client.get(f"/api/experiments/{exp['id']}/code/python").text
    assert {"knn": "KNNImputer", "iterative": "IterativeImputer"}[impute] in code and ("MissingIndicator" in code) == flag
    if flag and algo != "svm":  # 결측 표시 열이 피처로 들어감 (age·embarked에 빈 칸)
        assert any(f["feature"].startswith("missingindicator_") for f in exp["result"]["feature_importance"])
    assert any("결측 대체" in p for p in exp["hermes"]["points"])
    # 저장한 모델로 예측 (결측이 있는 새 데이터) — 대체·표시 열이 모델 안에 있어 그대로 동작
    new = datasets.read_dataset(store.get_dataset(ds)).head(30).drop(columns=["survived"])
    r = _predict(exp["id"], new)
    assert r.status_code == 200 and r.json()["n_predicted"] == 30, r.text
    if RSCRIPT is not None:
        rr = client.post(f"/api/experiments/{exp['id']}/r").json()
        assert rr["status"] == "success", rr["error"]
        if impute == "iterative" and algo == "linear_model":  # 반복 대체는 R도 같은 규칙 → 같은 결과에 가까움
            assert rr["comparison"]["verdict"]["level"] in ("match", "close"), rr["comparison"]["verdict"]
    bad = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "survived", "features": TITANIC, "impute": "mice"})
    assert bad.status_code == 400 and "결측 대체" in bad.json()["detail"]


def test_model_predict_regression_and_no_model():
    from app import datasets

    ds = _load("mtcars")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "ols", "target": "mpg",
                                                "features": ["wt", "hp", "cyl"]}).json()
    assert exp["has_model"]
    df = datasets.read_dataset(store.get_dataset(ds))
    out = _predict(exp["id"], df).json()
    assert out["stats"]["min"] > 0 and out["score"]["r2"] > 0.5
    exp2 = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "anova", "target": "mpg", "group": "cyl"}).json()
    assert exp2["has_model"] is False
    r = client.post(f"/api/experiments/{exp2['id']}/model/export")
    assert r.status_code == 400 and "모델" in r.json()["detail"]
    assert client.post("/api/open-folder", json={"path": r"C:\Windows"}).status_code == 400


def test_predict_script_edge_cases():
    """예측 스크립트 단위 시험: 참/거짓 범주, 학습 분할에 없던 클래스, 정답 열 자료형 차이."""
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    from app import predict_script as ps

    # 학습: flag는 빈칸이 섞여 object(True/False) → 범주형, 클래스 'c'는 학습 분할에 없음
    train = pd.DataFrame({"x": np.arange(40.0), "flag": [True, False, None, True] * 10})
    y = np.array([0, 1] * 20)
    classes = ["a", "b", "c"]
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), ["x"]),
                             ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                               ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["flag"])])
    model = Pipeline([("preprocess", pre), ("model", LogisticRegression())]).fit(train.astype({"flag": object}), y)
    bundle = {"hermes_model": 1, "kind": "sklearn", "task": "classification", "target": "label", "features": ["x", "flag"],
              "num_cols": ["x"], "cat_cols": ["flag"], "classes": classes, "model": model}
    new = pd.DataFrame({"x": [1.0, 2.0, 3.0], "flag": [True, False, True], "label": ["a", "b", "a"]})  # 빈칸 없는 bool
    X, warns = ps.prepare(bundle, new)
    assert list(X["flag"]) == [True, False, True] and not any("flag" in w for w in warns)
    out, summary = ps.predict(bundle, new)
    assert {"확률_a", "확률_b"} <= set(out.columns) and "확률_c" not in out.columns
    assert any("c" in w and "예측되지" in w for w in summary["warnings"])
    assert summary["score"]["n"] == 3
    # 처음 보는 범주는 경고
    _, warns = ps.prepare(bundle, pd.DataFrame({"x": [1.0], "flag": ["maybe"]}))
    assert any("학습 때 없던 값" in w for w in warns)
    # 정답 비교: 1 / 1.0 / '1' 같게
    assert ps.canon(1) == ps.canon(1.0) == ps.canon("1.0") == "1" and ps.canon("TRUE") == ps.canon(True) == "True"
    # 같은 이름 열이 이미 있으면 번호를 붙인다
    again, _ = ps.predict(bundle, out.drop(columns=["label"]))
    assert "예측_label_2" in again.columns


def test_goal_reply_rules_in_prompt():
    """분석 목표 답변 규칙(사용자 요청): 항상 전략·주의점·시나리오, 불가능하면 이유와 함께 거절."""
    from app.assistant import SYSTEM_PROMPT

    for s in ("### 분석 전략", "### 주의점", "**항상**", "이 목표는 이 데이터로는 분석할 수 없습니다.", "### 이유",
              "### 대신 할 수 있는 것", "scenario 액션은 넣지 않는다"):
        assert s in SYSTEM_PROMPT, s


def test_open_console_python_and_r(monkeypatch):
    """[▶ 콘솔에서 실행]: 실험 폴더에 코드·데이터를 두고 새 콘솔 창으로 띄운다 (창은 띄우지 않고 명령만 확인)."""
    from app import console

    ds = _load("titanic")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "decision_tree", "target": "survived",
                                                "features": TITANIC, "hyperparams": {"max_depth": 3}}).json()
    calls = []
    monkeypatch.setattr(console.subprocess, "Popen", lambda cmd, **kw: calls.append((cmd, kw)))
    r = client.post(f"/api/experiments/{exp['id']}/console/python")
    assert r.status_code == 200, r.text
    cmd, kw = calls[-1]
    folder = Path(r.json()["folder"])
    assert cmd[1:] == ["-i", "run_console.py"] and kw["cwd"] == folder
    assert (folder / "experiment.py").read_text(encoding="utf-8") == exp["code_python"]
    assert (folder / "titanic.csv").exists() and (folder / "run_console.py").exists()
    assert not any(k.startswith("HERMES_") for k in kw["env"]) and "MPLBACKEND" not in kw["env"]  # 그래프 창이 뜨도록
    if runner.find_rscript():
        r = client.post(f"/api/experiments/{exp['id']}/console/r")
        assert r.status_code == 200, r.text
        cmd, kw = calls[-1]
        assert "Rterm" in cmd[0] or cmd[0].endswith("R.exe")
        assert kw["env"]["R_PROFILE_USER"].endswith("run_console.R")
    assert client.post(f"/api/experiments/{exp['id']}/console/julia").status_code == 400


def test_open_rstudio(monkeypatch, tmp_path):
    """[RStudio로 열기]: 실험 폴더를 RStudio 프로젝트로 만들고 RStudio를 띄운다 (창은 띄우지 않음)."""
    from app import console

    ds = _load("titanic")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "decision_tree", "target": "survived",
                                                "features": TITANIC, "hyperparams": {"max_depth": 3}}).json()
    calls = []
    monkeypatch.setattr(console.subprocess, "Popen", lambda cmd, **kw: calls.append((cmd, kw)))
    monkeypatch.setattr(console, "find_rstudio", lambda: None)
    r = client.post(f"/api/experiments/{exp['id']}/rstudio")
    assert r.status_code == 400 and "RStudio" in r.json()["detail"] and not calls
    fake = tmp_path / "rstudio.exe"
    monkeypatch.setattr(console, "find_rstudio", lambda: str(fake))
    r = client.post(f"/api/experiments/{exp['id']}/rstudio")
    assert r.status_code == 200, r.text
    cmd, kw = calls[-1]
    folder, proj = Path(r.json()["folder"]), Path(r.json()["project"])
    assert cmd == [str(fake), str(proj)] and kw["cwd"] == folder and proj.suffix == ".Rproj"
    assert (folder / "experiment.R").read_text(encoding="utf-8") == exp["code_r"]
    assert (folder / "titanic.csv").exists() and "navigateToFile" in (folder / ".Rprofile").read_text(encoding="ascii")


def test_cross_site_requests_blocked():
    """다른 웹사이트에서 보낸 변경 요청(POST 등)은 403. 헤르메스 화면·출처 없는 요청·조회는 통과."""
    url = "/api/experiments/999999/console/python"
    for headers in ({"Origin": "https://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"},
                    {"Origin": "http://127.0.0.1.evil.example:8765"}, {"Origin": "http://["},
                    {"Origin": "http://127.0.0.1:8888", "Host": "127.0.0.1:8765"},  # 같은 PC의 다른 로컬 서버(Jupyter 등)
                    {"Sec-Fetch-Site": "same-site"}, {"Origin": "http://testserver", "Sec-Fetch-Site": "cross-site"}):
        r = client.post(url, headers=headers)
        assert r.status_code == 403, headers
        assert "다른 웹사이트" in r.json()["detail"]
    for headers in ({}, {"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"},
                    {"Origin": "http://127.0.0.1:51234", "Host": "127.0.0.1:51234"},  # 설치판 화면
                    {"Origin": "http://127.0.0.1:5173", "Host": "127.0.0.1:5173"}):  # 개발용 vite 프록시
        assert client.post(url, headers=headers).status_code == 404, headers  # 통과 후 '없는 실험'
    assert client.get("/api/health", headers={"Origin": "https://evil.example"}).status_code == 200


def test_open_rstudio_keeps_edits_and_user_profile(monkeypatch, tmp_path):
    """RStudio에서 고친 experiment.R은 다시 열어도 보존, 사용자 R_PROFILE_USER는 프로젝트 .Rprofile이 읽는다."""
    from app import console

    ds = _load("titanic")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "decision_tree", "target": "survived",
                                                "features": TITANIC, "hyperparams": {"max_depth": 2}}).json()
    monkeypatch.setattr(console.subprocess, "Popen", lambda cmd, **kw: None)
    monkeypatch.setattr(console, "find_rstudio", lambda: str(tmp_path / "rstudio.exe"))
    monkeypatch.setenv("R_PROFILE_USER", r"C:\내 설정\my.Rprofile")
    r = client.post(f"/api/experiments/{exp['id']}/rstudio").json()
    folder = Path(r["folder"])
    assert r["kept_edits"] is False
    prof = (folder / ".Rprofile").read_text(encoding="ascii")
    assert f'p <- "{console._r_str(r"C:\내 설정\my.Rprofile")}"' in prof and "{user_profile}" not in prof and prof.isascii()
    (folder / "experiment.R").write_text("# 내가 고친 코드\n", encoding="utf-8")
    r = client.post(f"/api/experiments/{exp['id']}/rstudio").json()
    assert r["kept_edits"] is True
    assert (folder / "experiment.R").read_text(encoding="utf-8") == "# 내가 고친 코드\n"
    assert not list(folder.glob("*.tmp"))


def test_new_supervised_extras():
    """MLP는 손실 곡선, 규제 선형 모델은 0이 아닌 계수 수를 결과에 담는다. 신경망 파트도 자동 탐색이 된다."""
    ds = _load("titanic")
    mlp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "mlp", "target": "survived",
                                                "features": TITANIC, "hyperparams": {"max_iter": 100, "early_stopping": True}}).json()
    lc = mlp["result"]["plots"]["loss_curve"]
    assert len(lc["loss"]) >= 2 and lc["val_score"] and len(lc["val_score"]) == len(lc["loss"])
    lasso = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "linear_model", "target": "survived",
                                                  "features": TITANIC, "hyperparams": {"penalty": "lasso", "alpha": 1.0}}).json()
    nz = lasso["result"]["coef_nonzero"]
    assert 0 <= nz["nonzero"] < nz["total"]  # 강한 L1 규제 → 일부 계수가 0
    t = client.post("/api/experiments/tune", json={"dataset_id": ds, "algorithm_id": "mlp", "target": "survived",
                                                   "features": TITANIC, "hyperparams": {"max_iter": 50}, "n_iter": 10})
    assert t.status_code == 200, t.text
    assert t.json()["status"] == "success" and t.json()["tuning"]["n_candidates"] >= 2


# ---------------------------------------------------------------- PyTorch 심층 신경망 (선택 설치)
def _has_torch():
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def test_torch_net_class_same_in_predict_script():
    """저장된 PyTorch 모델을 불러오려면 예측 스크립트의 클래스가 학습 코드와 같아야 한다."""
    import textwrap

    def body(text):
        start = text.rindex("\n", 0, text.index("# HERMES-TORCH-NET-BEGIN")) + 1  # 줄 맨 앞부터 (들여쓰기 포함)
        return textwrap.dedent(text[start:text.index("# HERMES-TORCH-NET-END")])

    tpl = (Path(__file__).parents[2] / "templates" / "python" / "_torch_net.j2").read_text(encoding="utf-8")
    ps = (Path(__file__).parents[1] / "app" / "predict_script.py").read_text(encoding="utf-8")
    assert body(ps).strip() == body(tpl).strip()


def test_component_required_and_install_errors(monkeypatch):
    from app import components

    ds = _load("iris")
    monkeypatch.setattr(components, "installed", lambda cid: False)
    r = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "torch_mlp", "target": "species", "features": IRIS})
    assert r.status_code == 400 and "PyTorch" in r.json()["detail"] and "설치" in r.json()["detail"]
    st = client.get("/api/components").json()["torch"]
    assert st["installed"] is False and st["size"]
    monkeypatch.setattr(components, "_uv", lambda: None)  # 설치 도구가 없으면 오류를 상태로 알려 준다
    assert client.post("/api/components/torch/install").json()["started"] is True
    for _ in range(50):
        st = client.get("/api/components").json()["torch"]
        if not st["installing"]:
            break
        import time

        time.sleep(0.1)
    assert st["installing"] is False and "uv" in st["error"]
    assert client.post("/api/components/nope/install").status_code == 400


@pytest.mark.skipif(not _has_torch(), reason="PyTorch 미설치")
@pytest.mark.parametrize("example,target,features,hp,metric", [
    ("titanic", "survived", TITANIC, {"epochs": 30, "hidden_layers": "64"}, "roc_auc"),
    ("iris", "species", IRIS, {"epochs": 60, "batch_size": 16}, "accuracy"),
    ("california_housing", "median_house_value", HOUSING, {"epochs": 5, "batch_size": 256}, "r2"),
])
def test_torch_mlp(example, target, features, hp, metric):
    ds = _load(example)
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "torch_mlp", "target": target,
                                                "features": features, "hyperparams": hp}).json()
    assert exp["status"] == "success", exp["error"] + "\n" + exp["log"][-2000:]
    res = exp["result"]
    assert metric in res["metrics"] and res["versions"]["torch"]
    assert len(res["plots"]["loss_curve"]["loss"]) >= 1 and res["feature_importance"]
    assert "HermesTorchNet" in exp["code_python"] and "Python 전용" in exp["code_r"]
    assert client.post(f"/api/experiments/{exp['id']}/r").status_code == 400  # R 비교 없음
    assert client.post(f"/api/experiments/{exp['id']}/console/r").status_code == 400
    # 저장한 모델로 예측 (예측 스크립트가 같은 클래스로 모델을 불러온다)
    from app import datasets

    df = datasets.read_dataset(store.get_dataset(ds)).head(30)
    r = _predict(exp["id"], df.drop(columns=[target]))
    assert r.status_code == 200, r.text
    assert r.json()["n_predicted"] == 30


@pytest.mark.skipif(not _has_torch(), reason="PyTorch 미설치")
def test_torch_mlp_tuning():
    ds = _load("iris")
    r = client.post("/api/experiments/tune", json={"dataset_id": ds, "algorithm_id": "torch_mlp", "target": "species",
                                                   "features": IRIS, "hyperparams": {"epochs": 20}, "n_iter": 10})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "success" and r.json()["tuning"]["n_candidates"] >= 2


def _has_tabnet():
    import importlib.util

    return _has_torch() and importlib.util.find_spec("pytorch_tabnet") is not None


@pytest.mark.skipif(not _has_tabnet(), reason="TabNet 미설치")
@pytest.mark.parametrize("example,target,features,hp,metric", [
    ("titanic", "survived", TITANIC, {"epochs": 20}, "roc_auc"),
    ("california_housing", "median_house_value", HOUSING, {"epochs": 5, "batch_size": 1024}, "r2"),
])
def test_tabnet(example, target, features, hp, metric):
    ds = _load(example)
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "tabnet", "target": target,
                                                "features": features, "hyperparams": hp}).json()
    assert exp["status"] == "success", exp["error"] + "\n" + exp["log"][-2000:]
    res = exp["result"]
    assert metric in res["metrics"] and res["versions"]["pytorch-tabnet"]
    assert len(res["plots"]["loss_curve"]["loss"]) >= 1 and res["plots"]["loss_curve"]["val_score"] and res["feature_importance"]
    assert "HermesTabNet" in exp["code_python"] and "Python 전용" in exp["code_r"]
    from app import datasets

    df = datasets.read_dataset(store.get_dataset(ds)).head(30)
    r = _predict(exp["id"], df.drop(columns=[target]))
    assert r.status_code == 200, r.text
    assert r.json()["n_predicted"] == 30


def test_tabnet_class_same_in_predict_script():
    """저장된 TabNet 모델을 불러오려면 예측 스크립트의 클래스가 학습 코드와 같아야 한다."""
    tpl = (Path(__file__).parents[2] / "templates" / "python" / "_tabnet.j2").read_text(encoding="utf-8")
    ps = (Path(__file__).parents[1] / "app" / "predict_script.py").read_text(encoding="utf-8")

    def body(text):
        return text[text.index("# HERMES-TABNET-BEGIN"):text.index("# HERMES-TABNET-END")]

    assert body(ps) == body(tpl)


@pytest.mark.skipif(not _has_tabnet(), reason="TabNet 미설치")
def test_tabnet_rare_class():
    """한 클래스가 아주 드물어도(1·3행) 검증 손실 계산에서 멈추지 않아야 한다."""
    import importlib

    import numpy as np

    src = (Path(__file__).parents[2] / "templates" / "python" / "_tabnet.j2").read_text(encoding="utf-8")
    g = {"np": np, "BaseEstimator": importlib.import_module("sklearn.base").BaseEstimator}
    exec(src, g)
    rng = np.random.default_rng(0)
    for k in (1, 3):
        X = rng.normal(size=(500, 3))
        y = np.array(["a"] * (300 - k) + ["b"] * 200 + ["c"] * k)
        m = g["HermesTabNet"](epochs=5).fit(X, y)
        assert m.predict_proba(X).shape == (500, 3) and set(m.predict(X)) <= {"a", "b", "c"}


@pytest.mark.skipif(not __import__("importlib").util.find_spec("prophet"), reason="Prophet 미설치")
def test_prophet_forecast():
    ds = _load("air_passengers")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "prophet", "target": "passengers", "group": "month",
                                                "features": [], "task": "forecast",
                                                "hyperparams": {"seasonality_mode": "multiplicative", "horizon": 12}}).json()
    assert exp["status"] == "success", exp["error"] + "\n" + exp["log"][-2000:]
    res = exp["result"]
    assert res["metrics"]["skill"] > 0.5 and res["versions"]["prophet"]
    assert len(res["forecast"]["future"]) == 12 and all(lo <= f <= hi for lo, f, hi in
                                                         zip(res["forecast"]["future_lo"], res["forecast"]["future"], res["forecast"]["future_hi"]))
    assert {c["term"] for c in res["coefficients"]} == {"trend_slope", "changepoints_used"}
    assert any("추세" in p for p in exp["hermes"]["points"]) and "library(prophet)" in exp["code_r"]
    # 구간 보정: 배율은 1 이상이고, 검증 구간 적중률이 지표로 나옴
    sc = res["forecast"]["interval_scale"]
    assert sc["test"] >= 1 and sc["future"] >= 1 and 0 <= res["metrics"]["interval_coverage"] <= 1
    if not RSCRIPT:
        return
    rr = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert rr["status"] == "success", f"{rr['error']}\n{rr['log'][-3000:]}"
    cmp_ = rr["comparison"]
    assert cmp_["agreement"]["forecast_rel_diff"] < 0.01, cmp_["agreement"]
    assert cmp_["verdict"]["level"] in ("match", "close"), cmp_["verdict"]


@pytest.mark.skipif(not _has_torch(), reason="PyTorch 미설치")
def test_patchtst_forecast():
    """PatchTST: 긴 시계열(CO2 월별)에서 단순 예측보다 낫고, 구간 보정·구조 정보가 나오며, R 버전은 없다."""
    ex = client.post("/api/examples/mauna_loa_co2").json()
    e = ex["example"]
    exp = client.post("/api/experiments", json={"dataset_id": ex["profile"]["dataset"]["id"], "algorithm_id": "patchtst", "target": e["target"],
                                                "group": e["group"], "features": [], "hyperparams": {"horizon": 12, "epochs": 100}}).json()
    assert exp["status"] == "success", exp["error"] + exp["log"][-2000:]
    res = exp["result"]
    assert res["metrics"]["skill"] > 0.5 and res["versions"]["torch"]
    fc = res["forecast"]
    assert len(fc["future"]) == 12 and all(lo <= f <= hi for lo, f, hi in zip(fc["future_lo"], fc["future"], fc["future_hi"]))
    assert fc["interval_scale"]["test"] >= 1 and 0 <= res["metrics"]["interval_coverage"] <= 1
    assert {c["term"] for c in res["coefficients"]} == {"lookback", "n_parameters"}
    # 입력 구간이 학습 창을 남기지 못할 만큼 길면 줄이고 경고
    r = client.post("/api/experiments/preview", json={"dataset_id": ex["profile"]["dataset"]["id"], "algorithm_id": "patchtst", "target": e["target"],
                                                     "group": e["group"], "features": [], "hyperparams": {"lookback": 512}}).json()
    assert any("줄였습니다" in w for w in r["warnings"]), r["warnings"]


# ---------------------------------------------------------------- 1단계 코드 리뷰 반영
@pytest.mark.skipif(not RSCRIPT, reason="Rscript 없음")
@pytest.mark.parametrize("hp", [{"penalty": "ridge", "alpha": 10}, {"penalty": "elasticnet", "alpha": 0.5, "l1_ratio": 0.5},
                                {"penalty": "lasso", "alpha": 0.3}])
def test_glmnet_matches_sklearn_regression(hp):
    """glmnet(gaussian)의 타겟 척도 보정: Ridge·ElasticNet도 Python과 같은 해가 나와야 한다."""
    ds = _load("mtcars")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "linear_model", "target": "mpg",
                                                "features": ["wt", "hp", "cyl", "disp"], "hyperparams": hp}).json()
    assert exp["status"] == "success"
    r = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert r["status"] == "success", r["error"]
    r2 = next(m for m in r["comparison"]["metrics"] if m["key"] == "r2")
    assert abs(r2["diff"]) < 1e-4, r2


def test_mlp_default_small_data_learns():
    """조기 종료 기본값 끔: 작은 데이터(iris)에서 MLP가 일찍 멈춰 찍기 수준에 머물지 않아야 한다."""
    ds = _load("iris")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "mlp", "target": "species",
                                                "features": IRIS, "hyperparams": {"hidden_layers": "32", "max_iter": 500}}).json()
    assert exp["status"] == "success" and exp["result"]["metrics"]["accuracy"] > 0.8


def test_nan_hyperparam_rejected():
    ds = _load("iris")
    r = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "linear_model", "target": "species",
                                              "features": IRIS, "hyperparams": {"alpha": "nan"}})
    assert r.status_code == 400 and "유한" in r.json()["detail"]


@pytest.mark.skipif(not _has_torch(), reason="PyTorch 미설치")
def test_torch_mlp_default_small_data_learns():
    """기본값(조기 종료 켬)으로 작은 데이터에서도 제대로 학습해야 한다 (검증 손실 기준·층화 분할)."""
    ds = _load("iris")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "torch_mlp", "target": "species",
                                                "features": IRIS}).json()
    assert exp["status"] == "success", exp["error"]
    assert exp["result"]["metrics"]["accuracy"] >= 0.9, exp["result"]["metrics"]
    # 첫 에포크부터 '개선 없음'으로 세면 인내(10) 직후에 멈춘다 — 검증 손실이 실제로 줄어드는 동안은 계속 학습해야 한다
    assert len(exp["result"]["plots"]["loss_curve"]["loss"]) > 11


def test_component_install_no_deadlock():
    """설치 요청·상태 조회가 서로 잠금을 기다리며 멈추지 않아야 한다 (installed()를 바꿔치기하지 않고)."""
    import threading

    from app import components

    out = {}
    t = threading.Thread(target=lambda: out.update(r=client.post("/api/components/torch/install").json(),
                                                   s=client.get("/api/components").json()), daemon=True)
    t.start()
    t.join(20)
    assert not t.is_alive(), "구성요소 API가 멈췄습니다 (교착 상태)"
    assert "torch" in out["s"]
    if out["r"].get("started"):  # torch가 없는 환경이면 실제 설치가 시작되므로 테스트에서는 결과만 확인
        with components._lock:
            components._jobs.pop("torch", None)


# ---------------------------------------------------------------- 2단계: 비지도학습 (군집 · 이상치 탐지)
def _example_features(example):
    body = client.post(f"/api/examples/{example}").json()
    ex = body["example"]
    feats = ex.get("features") or [c["name"] for c in body["profile"]["columns"] if not c["id_like"] and c["name"] != ex.get("target")]
    return body["profile"]["dataset"]["id"], ex, feats


UNSUP = [  # (예제, 알고리즘, 하이퍼파라미터 덮어쓰기, 기대 지표)
    ("wine", "kmeans", {}, "ari"),
    ("customers", "kmeans", {}, "ari"),
    ("usarrests", "hierarchical", {}, "silhouette"),
    ("faithful", "gmm", {}, "bic"),
    ("quakes", "dbscan", {}, "noise_ratio"),
    ("card_transactions", "isolation_forest", {}, "roc_auc"),
    ("machine_sensors", "lof", {}, "roc_auc"),
    ("wine", "hierarchical", {"linkage": "average", "n_clusters": 3}, "ari"),
    ("wine", "gmm", {"covariance_type": "diag", "n_components": 3}, "ari"),
    ("customers", "dbscan", {"eps": 0.9}, "ari"),
    ("wine", "lof", {}, "n_anomalies"),
    ("health_checkup", "mahalanobis", {}, "roc_auc"),
    ("health_checkup", "mahalanobis", {"robust": False}, "roc_auc"),
    ("health_checkup", "stat_outlier", {}, "roc_auc"),
    ("health_checkup", "stat_outlier", {"method": "mad"}, "roc_auc"),
    ("wine", "mahalanobis", {"robust": False}, "n_anomalies"),  # 13차원 MCD는 두 구현이 다른 국소 해를 찾을 수 있어 일반 추정으로
]


@pytest.mark.parametrize("example,algo,hp,metric", UNSUP)
def test_unsupervised(example, algo, hp, metric):
    ds, ex, feats = _example_features(example)
    ref = ex.get("target") or ""
    if algo in ("lof", "mahalanobis") and example == "wine":
        ref = ""  # 정답 열이 3가지라 이상치 탐지의 비교 열로는 못 씀
    hyper = {**(ex.get("hyperparams") or {}), **hp} if ex["algorithm"] == algo else hp
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": ref, "features": feats,
                                                "hyperparams": hyper}).json()
    assert exp["status"] == "success", exp.get("error", "") + "\n" + exp.get("log", "")[-3000:]
    r = exp["result"]
    assert metric in r["metrics"], r["metrics"]
    assert r["plots"]["scatter"]["x"] and r["profile"]["groups"]
    assert exp["hermes"]["headline"] and exp["hermes"]["results"]
    out = EXPERIMENTS_DIR / f"exp_{exp['id']:05d}" / "output.csv"
    assert out.exists()
    if r["task"] == "clustering":
        assert r["metrics"]["n_clusters"] >= 2
        if algo in ("kmeans", "gmm", "hierarchical"):
            assert len(r["plots"]["k_scan"]["k"]) >= 2
    else:
        assert 0 < r["metrics"]["anomaly_rate"] < 0.5 and r["top_anomalies"] and r["plots"]["score_hist"]["counts"]
    if not RSCRIPT:
        return
    rr = client.post(f"/api/experiments/{exp['id']}/r")
    assert rr.status_code == 200, rr.text
    r_run = rr.json()
    assert r_run["status"] == "success", f"{r_run['error']}\n{r_run['log'][-3000:]}"
    cmp_ = r_run["comparison"]
    assert cmp_["same_split"] and cmp_["agreement"], cmp_
    rows = {m["key"]: m for m in cmp_["metrics"]}
    assert set(r["metrics"]) <= set(rows), (set(r["metrics"]), set(rows))
    agr = cmp_["agreement"]
    if algo in ("hierarchical", "dbscan"):  # 난수 없는 정의 → 같은 군집, 같은 지표
        assert agr["ari"] > 0.999, agr
        for k in ("silhouette", "calinski_harabasz", "davies_bouldin"):
            if rows.get(k) and rows[k]["python"] is not None:
                assert abs(rows[k]["diff"]) < 1e-6 * max(1, abs(rows[k]["python"])), rows[k]
    elif algo == "lof":
        assert agr["score_spearman"] > 0.999 and agr["flag_jaccard"] > 0.95, agr
    elif algo == "mahalanobis" and hyper.get("robust", True):  # MCD 탐색은 근사 → 비슷하게 촘촘한 다른 묶음을 고를 수 있음
        assert agr["flag_jaccard"] > 0.9 and agr["score_spearman"] > 0.99, agr
    elif algo in ("stat_outlier", "mahalanobis"):  # 같은 정의 → 점수까지 같음
        assert agr["flag_jaccard"] == 1 and agr["score_rel_diff"] < 1e-6, agr
        assert cmp_["verdict"]["level"] == "match", cmp_["verdict"]
    elif algo == "isolation_forest":
        assert agr["score_spearman"] > 0.8, agr
    else:
        assert agr["ari"] > 0.8, agr


def test_unsupervised_spec_errors():
    ds, ex, feats = _example_features("wine")
    post = lambda **kw: client.post("/api/experiments/preview", json={"dataset_id": ds, "features": feats, **kw})  # noqa: E731
    r = post(algorithm_id="kmeans", target="", features=[])
    assert r.status_code == 400 and "피처" in r.json()["detail"]
    r = post(algorithm_id="isolation_forest", target="cultivar")
    assert r.status_code == 400 and "2가지" in r.json()["detail"]
    r = post(algorithm_id="kmeans", target="", hyperparams={"n_clusters": 999})
    assert r.status_code == 400
    ok = post(algorithm_id="kmeans", target="")
    assert ok.status_code == 200 and ok.json()["task"] == "clustering"
    code = ok.json()["code"]
    assert "REFERENCE = None" in code["python"] and "REFERENCE <- NULL" in code["r"] and "train_test_split" not in code["python"]
    ds2 = client.post("/api/examples/california_housing").json()["profile"]["dataset"]["id"]
    r = client.post("/api/experiments/preview", json={"dataset_id": ds2, "algorithm_id": "hierarchical", "target": "",
                                                       "features": HOUSING})
    assert r.status_code == 400 and "행 이하" in r.json()["detail"]


def test_unsupervised_output_dataset_and_save():
    ds, ex, feats = _example_features("customers")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "kmeans", "target": "segment",
                                                "features": feats, "hyperparams": {"n_clusters": 5}}).json()
    assert exp["status"] == "success"
    saved = client.post(f"/api/experiments/{exp['id']}/output/save").json()["path"]
    import pandas as pd

    df = pd.read_csv(saved, encoding="utf-8-sig")
    assert "군집" in df.columns and len(df) == 600 and set(df["군집"]) == {1, 2, 3, 4, 5}
    body = client.post(f"/api/experiments/{exp['id']}/output/dataset").json()
    assert body["from_experiment"]["column"] == "군집"
    assert any(c["name"] == "군집" for c in body["profile"]["columns"])
    # 군집 번호를 타겟으로 지도학습 (군집 규칙 설명)
    tree = client.post("/api/experiments", json={"dataset_id": body["profile"]["dataset"]["id"], "algorithm_id": "decision_tree",
                                                 "target": "군집", "features": ["age", "annual_income", "spending_score"],
                                                 "hyperparams": {"max_depth": 4}}).json()
    assert tree["status"] == "success" and tree["result"]["metrics"]["accuracy"] > 0.7
    # 지도학습 실험에는 결과 데이터가 없다
    assert client.post(f"/api/experiments/{tree['id']}/output/save").status_code == 404


def test_new_examples_load():
    for ex in client.get("/api/examples").json():
        body = client.post(f"/api/examples/{ex['id']}").json()
        assert body["profile"]["n_rows"] >= 10 and body["hermes"]["points"], ex["id"]


def _upload_df(df, name="edge.csv"):
    import io

    buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    return client.post("/api/datasets", files={"file": (name, buf, "text/csv")}).json()["profile"]["dataset"]["id"]


def test_unsupervised_edge_cases_python_r_parity():
    """리뷰에서 재현된 경우: 전부 결측인 피처, 최빈값 동률, T/F 열 — Python과 R이 같은 행렬로 같은 군집을 만들어야 한다."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({
        "a": np.r_[rng.normal(0, 1, 30), rng.normal(5, 1, 30)],
        "b": np.r_[rng.normal(0, 1, 30), rng.normal(5, 1, 30)],
        "empty": [None] * n,
        "cat": ["a"] * 20 + ["B"] * 20 + [None] * 20,
        "tf": ["T", "F"] * 30,
    })
    ds = _upload_df(df)
    prev = client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": "hierarchical", "target": "",
                                                          "features": ["a", "b", "empty", "cat", "tf"]}).json()
    assert any("empty" in w for w in prev["warnings"])
    r = client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": "kmeans", "target": "", "features": ["empty"]})
    assert r.status_code == 400
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "hierarchical", "target": "",
                                                "features": ["a", "b", "empty", "cat", "tf"], "hyperparams": {"n_clusters": 3}}).json()
    assert exp["status"] == "success", exp.get("log", "")[-2000:]
    assert exp["result"]["n_encoded"] == 2 + 2 + 2  # a, b + cat 원-핫 2 + tf 원-핫 2
    if not RSCRIPT:
        return
    rr = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert rr["status"] == "success", rr["log"][-2000:]
    assert rr["comparison"]["agreement"]["ari"] > 0.999, rr["comparison"]
    # 군집 번호도 Python과 같게 (크기순)
    py = (EXPERIMENTS_DIR / f"exp_{exp['id']:05d}" / "labels.txt").read_text().split()
    rl = (EXPERIMENTS_DIR / f"exp_{exp['id']:05d}" / "r" / "labels.txt").read_text().split()
    assert py == rl


def test_unsupervised_distinct_rows_and_privacy():
    import pandas as pd

    from app import assistant

    df = pd.DataFrame({"c": ["x", "y", "z"] * 20, "n": [1.0] * 60})
    ds = _upload_df(df)
    r = client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": "kmeans", "target": "",
                                                       "features": ["c", "n"], "hyperparams": {"n_clusters": 5}})
    assert r.status_code == 400 and "3가지" in r.json()["detail"]
    # 비서(LLM)에게는 범주 값·작은 묶음 없이 집계치만
    ds2, ex, feats = _example_features("card_transactions")
    exp = client.post("/api/experiments", json={"dataset_id": ds2, "algorithm_id": "isolation_forest", "target": "is_fraud",
                                                "features": feats, "hyperparams": {"contamination": 0.02}}).json()
    s = json.dumps(assistant._result_summary(exp["result"]), ensure_ascii=False)
    assert "전자제품" not in s and "top_anomalies" not in s and "scatter" not in s and '"positive"' not in s


# ---------------------------------------------------------------- 3단계: 차원축소
REDUCE = [  # (예제, 알고리즘, 하이퍼파라미터 덮어쓰기)
    ("state_x77", "pca", {}),
    ("usarrests_pca", "pca", {"n_components": 4}),
    ("wine_pca", "pca", {"scale": False}),
    ("customers", "pca", {"n_components": 3}),  # 범주형(gender) 원-핫 포함
    ("personality_survey", "factor_analysis", {}),
    ("student_scores", "factor_analysis", {"rotation": "none"}),
    ("usarrests_pca", "factor_analysis", {"n_factors": 1}),
    ("digits_tsne", "tsne", {}),
    ("swiss_roll", "tsne", {"perplexity": 20, "max_iter": 500}),
    ("sensor_mixing", "ica", {}),
    ("state_x77", "ica", {"n_components": 2}),  # 표준화 + 정답 열(region)
    ("shopping_baskets", "nmf", {}),
    ("topic_words", "nmf", {}),
    ("customers", "nmf", {"n_components": 2}),  # 범주형(gender) 원-핫 포함
]


@pytest.mark.parametrize("example,algo,hp", REDUCE, ids=[f"{e}-{a}" for e, a, _ in REDUCE])
def test_reduction(example, algo, hp):
    ds, ex, feats = _example_features(example)
    ref = ex.get("target") or ""
    hyper = {**(ex.get("hyperparams") or {}), **hp} if ex["algorithm"] == algo else hp
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": ref, "features": feats,
                                                "hyperparams": hyper}).json()
    assert exp["status"] == "success", exp.get("error", "") + "\n" + exp.get("log", "")[-3000:]
    r = exp["result"]
    m = r["metrics"]
    assert r["task"] == "reduction" and 0.5 < m["trustworthiness"] <= 1
    assert len(r["plots"]["embed"]["x"]) == min(r["n_rows"], 3000) or len(r["plots"]["embed"]["x"]) <= 3000
    assert exp["hermes"]["headline"] and exp["hermes"]["results"]
    k = m["n_components"]
    cols = r["reduction"]["columns"]
    assert len(cols) == k
    import pandas as pd

    out = pd.read_csv(EXPERIMENTS_DIR / f"exp_{exp['id']:05d}" / "output.csv", encoding="utf-8-sig")
    assert set(cols) <= set(out.columns) and len(out) == r["n_rows"]
    if algo == "pca":
        assert 0 < m["explained_variance"] <= 1 and len(r["plots"]["scree"]["ratio"]) >= k
        lo = r["plots"]["loadings"]
        if hyper.get("scale", True):  # 표준화했으면 적재량 = 변수와 주성분의 상관 → |값| ≤ 1
            assert max(abs(v) for row in lo["values"] for v in row) <= 1 + 1e-9
    if algo == "factor_analysis":
        assert 0 < m["kmo"] <= 1 and len(r["reduction"]["uniqueness"]) == r["n_encoded"]
    if ref:
        assert "ref_silhouette" in m and r["plots"]["embed"]["group"]
    if not RSCRIPT:
        return
    rr = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert rr["status"] == "success", f"{rr['error']}\n{rr['log'][-3000:]}"
    cmp_ = rr["comparison"]
    rows = {x["key"]: x for x in cmp_["metrics"]}
    assert set(m) <= set(rows), (set(m), set(rows))
    agr = cmp_["agreement"]
    if algo == "tsne":  # 좌표는 달라도 이웃 구조와 지도 품질은 비슷해야
        assert agr["neighbor_overlap"] > 0.4 and abs(rows["trustworthiness"]["diff"]) < 0.03, (agr, rows["trustworthiness"])
        assert cmp_["verdict"]["level"] in ("match", "close")
    else:  # PCA·요인분석: 같은 축, 같은 지표
        assert agr["component_corr"] > 0.9999 and agr["neighbor_overlap"] > 0.99, agr
        for key, row in rows.items():
            if row["python"] is not None and key != "fit_p_value":
                assert abs(row["diff"]) <= 1e-5 * max(1, abs(row["python"])), row
        assert cmp_["verdict"]["level"] in ("match", "close")
        # 행별 점수도 부호까지 같아야 (부호 규칙을 두 언어가 똑같이 적용)
        d = EXPERIMENTS_DIR / f"exp_{exp['id']:05d}"
        py = [[float(v) for v in x.split()] for x in (d / "embedding.txt").read_text().split("\n") if x.strip()]
        rl = [[float(v) for v in x.split()] for x in (d / "r" / "embedding.txt").read_text().split("\n") if x.strip()]
        assert max(abs(a - b) for pr, rr_ in zip(py, rl) for a, b in zip(pr, rr_)) < 1e-4


def test_reduction_spec_errors():
    import numpy as np
    import pandas as pd

    ds, ex, feats = _example_features("student_scores")
    post = lambda **kw: client.post("/api/experiments/preview", json={"dataset_id": ds, "target": "", **kw})  # noqa: E731
    # 요인분석: 범주형은 빼고 경고, 요인이 너무 많으면 오류(자유도 < 0), 변수가 3개 미만이면 오류
    ok = post(algorithm_id="factor_analysis", features=feats + ["track"])
    feat_line = lambda body: next(x for x in body["code"]["python"].splitlines() if x.startswith("FEATURES ="))  # noqa: E731
    assert ok.status_code == 200 and any("범주형" in w for w in ok.json()["warnings"]) and '"track"' not in feat_line(ok.json())
    r = post(algorithm_id="factor_analysis", features=feats, hyperparams={"n_factors": 5})
    assert r.status_code == 400 and "최대 4개" in r.json()["detail"]
    r = post(algorithm_id="factor_analysis", features=["math", "physics"])
    assert r.status_code == 400 and "3개 이상" in r.json()["detail"]
    # PCA: 주성분 수 > 변수 수
    r = post(algorithm_id="pca", features=["math", "physics", "chemistry"], hyperparams={"n_components": 4})
    assert r.status_code == 400 and "최대 3개" in r.json()["detail"]
    r = post(algorithm_id="pca", features=["math"])
    assert r.status_code == 400 and "2개 이상" in r.json()["detail"]
    # t-SNE: 퍼플렉서티가 행 수에 비해 큼, 행 수 상한
    small = _upload_df(pd.DataFrame(np.random.default_rng(1).normal(size=(40, 3)), columns=["a", "b", "c"]))
    r = client.post("/api/experiments/preview", json={"dataset_id": small, "algorithm_id": "tsne", "target": "", "features": ["a", "b", "c"]})
    assert r.status_code == 400 and "퍼플렉서티" in r.json()["detail"]
    ds2 = client.post("/api/examples/california_housing").json()["profile"]["dataset"]["id"]
    r = client.post("/api/experiments/preview", json={"dataset_id": ds2, "algorithm_id": "tsne", "target": "", "features": HOUSING})
    assert r.status_code == 400 and "행 이하" in r.json()["detail"]
    # 요인분석: 값이 하나뿐인 열은 빼고 경고
    const = _upload_df(pd.DataFrame(np.random.default_rng(2).normal(size=(50, 4)), columns=list("abcd")).assign(k=1.0))
    r = client.post("/api/experiments/preview", json={"dataset_id": const, "algorithm_id": "factor_analysis", "target": "",
                                                       "features": list("abcdk"), "hyperparams": {"n_factors": 1}}).json()
    assert '"k"' not in feat_line(r) and any("하나뿐" in w for w in r["warnings"])


def test_reduction_output_dataset_and_privacy():
    from app import assistant

    ds, ex, feats = _example_features("wine_pca")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "pca", "target": "cultivar", "features": feats,
                                                "hyperparams": {"n_components": 3}}).json()
    assert exp["status"] == "success"
    body = client.post(f"/api/experiments/{exp['id']}/output/dataset").json()
    fe = body["from_experiment"]
    assert fe["task"] == "reduction" and fe["components"] == ["PC1", "PC2", "PC3"] and fe["reference"] == "cultivar"
    # 주성분 3개만으로 품종 분류
    clf = client.post("/api/experiments", json={"dataset_id": body["profile"]["dataset"]["id"], "algorithm_id": "linear_model",
                                                "target": "cultivar", "features": fe["components"]}).json()
    assert clf["status"] == "success" and clf["result"]["metrics"]["accuracy"] > 0.85
    # 비서(LLM)에게: 원-핫 열(이름에 범주 값)의 적재량과 지도 좌표는 보내지 않음
    ds2, _, feats2 = _example_features("customers")
    exp2 = client.post("/api/experiments", json={"dataset_id": ds2, "algorithm_id": "pca", "target": "segment",
                                                 "features": feats2}).json()
    assert exp2["status"] == "success"
    s = assistant._result_summary(exp2["result"])
    dumped = json.dumps(s, ensure_ascii=False)
    assert "annual_income" in s["loadings"]["by_feature"] and "gender_F" not in dumped and "embed" not in dumped
    assert "VIP" not in dumped


def test_reduction_review_edge_cases():
    """리뷰에서 재현된 경우: 특이 상관행렬(중복 열·행 ≤ 변수), 원-핫 이름 충돌, 주성분 수 = 행 수, 상수 피처."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(5)
    prev = lambda ds, algo, feats, **hp: client.post("/api/experiments/preview", json={  # noqa: E731
        "dataset_id": ds, "algorithm_id": algo, "target": "", "features": feats, "hyperparams": hp})
    df = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    ds = _upload_df(df.assign(g=df["a"]))
    r = prev(ds, "factor_analysis", list("abcdg"), n_factors=1)
    assert r.status_code == 400 and "a·g" in r.json()["detail"]
    wide = _upload_df(pd.DataFrame(rng.normal(size=(10, 12)), columns=[f"v{i}" for i in range(12)]))
    r = prev(wide, "factor_analysis", [f"v{i}" for i in range(12)], n_factors=1)
    assert r.status_code == 400 and "행 수가 변수 수보다" in r.json()["detail"]
    r = prev(wide, "pca", [f"v{i}" for i in range(12)], n_components=10)
    assert r.status_code == 400 and "최대 9개" in r.json()["detail"]
    clash = _upload_df(pd.DataFrame({"c_x": rng.normal(size=30), "c": ["x", "y"] * 15, "z": rng.normal(size=30)}))
    r = prev(clash, "pca", ["c_x", "c", "z"])
    assert r.status_code == 400 and "겹칩니다" in r.json()["detail"]
    const = _upload_df(pd.DataFrame({"a": [1.0] * 30, "b": [2.0] * 30}))
    r = prev(const, "pca", ["a", "b"])
    assert r.status_code == 400 and "하나뿐" in r.json()["detail"]
    pc = _upload_df(df.assign(PC1=1.0))
    ok = prev(pc, "pca", list("abcd"))
    assert ok.status_code == 200 and any("PC1" in w for w in ok.json()["warnings"])



SELECT = [  # (예제, 알고리즘, 하이퍼파라미터 덮어쓰기)
    ("feature_noise", "mutual_info", {}),
    ("titanic", "mutual_info", {"n_select": 3}),  # 분류 + 범주형 피처
    ("diabetes_lasso", "lasso_select", {}),
    ("breast_cancer_rfe", "lasso_select", {"strength": 0.1}),  # 이진 로지스틱 L1
    ("iris", "lasso_select", {"strength": 0.2}),  # 다중 클래스
    ("breast_cancer_rfe", "rfe", {}),
    ("titanic", "rfe", {"n_select": 3}),  # 범주형 원-핫 묶음
    ("mtcars_rfe", "rfe", {}),
    ("credit_default", "permutation_select", {}),
]


@pytest.mark.parametrize("example,algo,hp", SELECT, ids=[f"{e}-{a}" for e, a, _ in SELECT])
def test_feature_selection(example, algo, hp):
    ds, ex, feats = _example_features(example)
    target = ex["target"]
    feats = [f for f in feats if f != target]
    hyper = {**(ex.get("hyperparams") or {}), **hp} if ex["algorithm"] == algo else hp
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": target, "features": feats,
                                                "hyperparams": hyper}).json()
    assert exp["status"] == "success", exp.get("error", "") + "\n" + exp.get("log", "")[-3000:]
    r, m = exp["result"], exp["result"]["metrics"]
    sel = r["selection"]
    key = "accuracy" if r["task"] == "classification" else "r2"
    assert {key, f"{key}_all", "n_selected", "n_features"} <= set(m) and m["n_features"] == len(feats)
    assert sorted(f["name"] for f in sel["features"]) == sorted(feats) and [f["rank"] for f in sel["features"]] == list(range(1, len(feats) + 1))
    assert sel["selected"] == [f["name"] for f in sel["features"] if f["selected"]] and m["n_selected"] == len(sel["selected"])
    if "n_select" in hyper:
        assert len(sel["selected"]) == hyper["n_select"]
    assert exp["hermes"]["headline"] and any("골랐습니다" in x for x in exp["hermes"]["results"])
    if not RSCRIPT:
        return
    rr = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert rr["status"] == "success", f"{rr['error']}\n{rr['log'][-3000:]}"
    cmp_ = rr["comparison"]
    agr = cmp_["agreement"]
    assert cmp_["same_split"] and agr is not None
    rows = {x["key"]: x for x in cmp_["metrics"]}
    assert abs(rows[f"{key}_all"]["diff"]) < 1e-3, rows[f"{key}_all"]  # 같은 행·같은 기준 모델 → 전체 피처 성능은 같아야
    if algo in ("rfe", "lasso_select"):  # 결정적 방법: 같은 피처, 같은 점수
        assert agr["selected_jaccard"] == 1 and agr["score_rel_diff"] < 1e-3, agr
        # L1 로지스틱(saga, 허용 오차 1e-6)은 소수 6자리까지는 안 맞을 수 있음 → '거의 같음'
        assert cmp_["verdict"]["level"] == "match" or (algo == "lasso_select" and r["task"] == "classification" and cmp_["verdict"]["level"] == "close")
    elif algo == "mutual_info":  # 동점 깨기 잡음만 다름
        assert agr["selected_jaccard"] >= 0.6 and agr["rank_corr"] > 0.8, agr
    else:  # 순열 중요도: 난수가 달라도 상위 피처는 겹쳐야
        assert agr["selected_jaccard"] >= 0.5, agr


def test_feature_selection_spec_errors():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(9)
    df = pd.DataFrame(rng.normal(size=(100, 3)), columns=list("abc")).assign(y=rng.normal(size=100), neg=rng.normal(size=100))
    ds = _upload_df(df)
    prev = lambda algo, feats, target="y", **hp: client.post("/api/experiments/preview", json={  # noqa: E731
        "dataset_id": ds, "algorithm_id": algo, "target": target, "features": feats, "hyperparams": hp})
    r = prev("mutual_info", ["a", "b", "c"], n_select=3)
    assert r.status_code == 400 and "보다 작아야" in r.json()["detail"]
    r = prev("rfe", ["a"])
    assert r.status_code == 400 and "2개 이상" in r.json()["detail"]
    r = prev("lasso_select", list("abc"))
    assert r.status_code == 200
    r = client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": "nmf", "target": "", "features": ["a", "neg"],
                                                       "hyperparams": {"n_components": 1}})
    assert r.status_code == 400 and "음수" in r.json()["detail"] and "a" in r.json()["detail"]
    small = _upload_df(df.head(40))
    r = client.post("/api/experiments/preview", json={"dataset_id": small, "algorithm_id": "permutation_select", "target": "y",
                                                       "features": list("abc"), "hyperparams": {"n_select": 2}})
    assert r.status_code == 400 and "40개 이상" in r.json()["detail"]


def test_feature_selection_review_edge_cases():
    """리뷰에서 나온 경우: 값 하나뿐인 범주형·전부 결측 피처는 빼고 실행, 학습 행이 1개 남는 클래스는 막음."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(11)
    n = 120
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.choice(["x", "y"], n),
                       "country": "KR", "empty": np.nan})
    df["y"] = np.where(df.a + rng.normal(0, 0.5, n) > 0, "yes", "no")
    ds = _upload_df(df)
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "rfe", "target": "y",
                                                "features": ["a", "b", "c", "country", "empty"], "hyperparams": {"n_select": 2}}).json()
    assert exp["status"] == "success", exp.get("error")
    assert any("country" in w and "empty" in w for w in exp["hermes"]["results"])
    assert {f["name"] for f in exp["result"]["selection"]["features"]} == {"a", "b", "c"}
    if RSCRIPT:
        rr = client.post(f"/api/experiments/{exp['id']}/r").json()
        assert rr["status"] == "success", rr["error"]
        assert rr["comparison"]["agreement"]["selected_jaccard"] == 1
    rare = _upload_df(df.assign(y=["rare"] * 2 + list(df.y[2:])))
    r = client.post("/api/experiments/preview", json={"dataset_id": rare, "algorithm_id": "lasso_select", "target": "y",
                                                       "features": ["a", "b"], "hyperparams": {}})
    assert r.status_code == 400 and "rare" in r.json()["detail"]


FORECAST = ["air_passengers", "air_passengers_hw", "mauna_loa_co2", "nile", "uk_gas", "nottingham_temp", "lynx", "store_sales", "building_power"]


@pytest.mark.parametrize("example", FORECAST)
def test_forecast_examples(example):
    """시계열 예제: 검증 구간·미래 예측·잔차 진단이 나오고, R(arima·HoltWinters)과 예측값이 같아야 한다."""
    body = client.post(f"/api/examples/{example}").json()
    ex = body["example"]
    exp = client.post("/api/experiments", json={"dataset_id": body["profile"]["dataset"]["id"], "algorithm_id": ex["algorithm"],
                                                "target": ex["target"], "features": [], "group": ex["group"],
                                                "hyperparams": ex.get("hyperparams") or {}}).json()
    assert exp["status"] == "success", exp.get("error", "") + "\n" + exp.get("log", "")[-3000:]
    r, m = exp["result"], exp["result"]["metrics"]
    f = r["forecast"]
    assert r["task"] == "forecast" and {"rmse", "mae", "naive_rmse", "skill", "interval_coverage"} <= set(m)
    n = len(f["y"])
    assert len(f["x"]) == n and f["n_train"] + r["n_test"] == n and len(f["test_pred"]) == r["n_test"]
    h = (ex.get("hyperparams") or {}).get("horizon", 12)
    assert len(f["future"]) == len(f["x_future"]) == h and all(lo <= v <= hi for lo, v, hi in zip(f["future_lo"], f["future"], f["future_hi"]))
    assert f["resid_acf"] and exp["hermes"]["headline"]
    if not RSCRIPT:
        return
    rr = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert rr["status"] == "success", f"{rr['error']}\n{rr['log'][-3000:]}"
    cmp_ = rr["comparison"]
    assert cmp_["same_split"] and cmp_["agreement"]["same_order"]
    assert cmp_["agreement"]["forecast_rel_diff"] < 2e-3, cmp_["agreement"]
    assert cmp_["verdict"]["level"] in ("match", "close")


def test_forecast_auto_order_and_spec_errors():
    """ARIMA 차수 자동 탐색, 시간 열 검사(정렬·중복), 계절 주기에 비해 짧은 데이터, 로그 변환 조건."""
    import numpy as np
    import pandas as pd

    body = client.post("/api/examples/air_passengers").json()
    ds = body["profile"]["dataset"]["id"]
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "arima", "target": "passengers", "features": [],
                                                "group": "month", "hyperparams": {"auto": True, "log": True, "d": 1, "D": 1}}).json()
    assert exp["status"] == "success", exp.get("error")
    f = exp["result"]["forecast"]
    assert len(f["order"]) == 3 and f["order"][1] == 1 and f["seasonal_order"][1] == 1
    if RSCRIPT:
        rr = client.post(f"/api/experiments/{exp['id']}/r").json()
        assert rr["status"] == "success" and rr["comparison"]["agreement"]["same_order"], rr["comparison"]["agreement"]

    def preview(df, algo="holt_winters", hp=None, group="t"):
        ds = _upload_df(df, "ts.csv")
        return client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": algo, "target": "y", "features": [],
                                                             "group": group, "hyperparams": hp or {}})

    t = pd.date_range("2020-01-01", periods=40, freq="MS").strftime("%Y-%m-%d")
    y = np.arange(40.0) + 10
    r = preview(pd.DataFrame({"t": t[::-1], "y": y}))
    assert r.status_code == 400 and "정렬" in r.json()["detail"]
    r = preview(pd.DataFrame({"t": list(t[:20]) * 2, "y": y}))
    assert r.status_code == 400 and "여러 번" in r.json()["detail"]
    r = preview(pd.DataFrame({"t": t[:20], "y": y[:20]}), hp={"season": "12"})  # 직접 고른 주기 12, 학습 16시점 < 26 → 오류
    assert r.status_code == 400 and "두 주기" in r.json()["detail"]
    r = preview(pd.DataFrame({"t": t[:20], "y": y[:20]}))  # 자동이면 계절성 없이 맞추고 경고
    assert r.status_code == 200 and any("계절성 없이" in w for w in r.json()["warnings"])
    r = preview(pd.DataFrame({"t": t, "y": np.full(40, 3.0)}))
    assert r.status_code == 400 and "모두 같아" in r.json()["detail"]
    bd = pd.bdate_range("2024-01-01", periods=60).strftime("%Y-%m-%d")  # 평일만 → 주기 5
    r = preview(pd.DataFrame({"t": bd, "y": np.sin(np.arange(60)) + 5}))
    assert r.status_code == 200 and any("5시점 주기" in w for w in r.json()["warnings"])
    r = preview(pd.DataFrame({"t": t, "y": y - 20}), hp={"log": True})
    assert r.status_code == 400 and "로그" in r.json()["detail"]
    r = preview(pd.DataFrame({"t": t, "y": [str(v) + "개" for v in y]}))
    assert r.status_code == 400 and "수치형" in r.json()["detail"]
    r = preview(pd.DataFrame({"t": t, "y": y}), hp={"season": "none"})  # 계절성 없이는 짧아도 됨
    assert r.status_code == 200


SURVIVAL = ["lung_km", "lung_cox", "veteran_km", "veteran_cox", "pbc_cox", "customer_churn", "machine_failure"]


@pytest.mark.parametrize("example", SURVIVAL)
def test_survival_examples(example):
    """생존분석 예제: 생존곡선(그룹별)·Cox 계수가 나오고, R survival 패키지와 같은 값이어야 한다."""
    body = client.post(f"/api/examples/{example}").json()
    ex = body["example"]
    exp = client.post("/api/experiments", json={"dataset_id": body["profile"]["dataset"]["id"], "algorithm_id": ex["algorithm"],
                                                "target": ex["target"], "features": ex.get("features") or [], "group": ex["group"],
                                                "hyperparams": ex.get("hyperparams") or {}}).json()
    assert exp["status"] == "success", exp.get("error", "") + "\n" + exp.get("log", "")[-3000:]
    r, m = exp["result"], exp["result"]["metrics"]
    assert r["task"] == "survival" and m["n_events"] > 0
    groups = r["survival"]["groups"]
    assert groups and all(len(g["times"]) == len(g["surv"]) == len(g["lower"]) == len(g["upper"]) for g in groups)
    assert all(lo <= s <= hi + 1e-12 for g in groups for lo, s, hi in zip(g["lower"], g["surv"], g["upper"]) if lo is not None)
    if ex["algorithm"] == "cox":
        assert 0.5 < m["concordance"] <= 1 and all("hazard_ratio" in c for c in r["coefficients"])
    else:
        assert len(groups) >= 2 and 0 <= m["p_value"] <= 1
    assert exp["hermes"]["headline"]
    if not RSCRIPT:
        return
    rr = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert rr["status"] == "success", f"{rr['error']}\n{rr['log'][-3000:]}"
    cmp_ = rr["comparison"]
    bad = [x for x in cmp_["metrics"] + cmp_["coefficients"] if x["python"] is not None and (x["r"] is None or abs(x["r"] - x["python"]) > 1e-4 * max(1, abs(x["python"])))]
    assert not bad, bad
    assert cmp_["verdict"]["level"] in ("match", "close")


def test_survival_spec_errors():
    """사건 열 해석(0/1·이름으로 사건 값 찾기), 음수 시간, KM 그룹 수, Cox 사건 수 대비 계수."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(1)
    base = pd.DataFrame({"t": rng.exponential(10, 60).round(1), "e": rng.integers(0, 2, 60), "g": rng.choice(["a", "b"], 60), "x": rng.normal(size=60)})

    def preview(df, algo="kaplan_meier", features=("g",), group="e"):
        ds = _upload_df(df, "sv.csv")
        return client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": algo, "target": "t", "features": list(features),
                                                             "group": group, "hyperparams": {}})

    assert preview(base).status_code == 200
    r = preview(base.assign(e=base.e + 1))
    assert r.status_code == 400 and "0(중도절단)" in r.json()["detail"]
    r = preview(base.assign(e=np.where(base.e == 1, "사망", "생존")))
    assert r.status_code == 200 and any("'사망'" in w for w in r.json()["warnings"])
    r = preview(base.assign(e=np.where(base.e == 1, "A", "B")))
    assert r.status_code == 400 and "사건을 알 수 없" in r.json()["detail"]
    r = preview(base.assign(t=base.t - 20))
    assert r.status_code == 400 and "음수" in r.json()["detail"]
    r = preview(base, features=("x",))
    assert r.status_code == 400 and "10종류 이하" in r.json()["detail"]
    r = preview(base, algo="cox", features=())
    assert r.status_code == 400 and "설명 변수" in r.json()["detail"]
    r = preview(base.assign(c=[f"k{i % 25}" for i in range(60)]), algo="cox", features=("c",))
    assert r.status_code == 400 and "2배" in r.json()["detail"]


def test_survival_edge_cases_match_r():
    """검토에서 나온 경계 사례: 기대 사건 0인 그룹(로그순위), 빈 값이 섞인 참/거짓 사건 열, 참/거짓 그룹 열, 점수 동점이 많은 Cox."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    n = 80
    df = pd.DataFrame({"t": np.r_[rng.exponential(10, n - 2) + 2, [1.0, 1.5]], "e": np.r_[rng.random(n - 2) < 0.7, [False, False]],
                       "g": np.r_[rng.choice(["a", "b"], n - 2), ["c", "c"]], "flag": rng.random(n) < 0.3})
    df["e"] = df["e"].astype(object)
    df.loc[5, "e"] = None  # 빈 값 → pandas는 object(True/False), R은 logical
    ds = _upload_df(df, "edge.csv")
    for algo, feats in (("kaplan_meier", ["g"]), ("kaplan_meier", ["flag"]), ("cox", ["flag"])):
        exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "t", "features": feats,
                                                    "group": "e", "hyperparams": {}}).json()
        assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
        r = exp["result"]
        if feats == ["g"]:
            assert r["survival"]["logrank"]["df"] == 1  # 그룹 c는 기대 사건 0 → 자유도에서 빠짐
        if algo == "cox":
            assert [g["name"] for g in r["survival"]["groups"]] == ["위험 낮음", "위험 높음"]  # 점수 두 가지 → 두 그룹
        if not RSCRIPT:
            continue
        rr = client.post(f"/api/experiments/{exp['id']}/r").json()
        assert rr["status"] == "success", rr["error"]
        cmp_ = rr["comparison"]
        bad = [x for x in cmp_["metrics"] + cmp_["coefficients"] if (x["python"] is None) != (x["r"] is None)
               or (x["python"] is not None and abs(x["r"] - x["python"]) > 1e-6 * max(1, abs(x["python"])))]
        assert not bad, (algo, feats, bad)


# ---------------------------------------------------------------- 데이터 탐색 집계 (시각화 '데이터 탐색' 탭)
def _explore(ds_id: str, **q):
    r = client.get(f"/api/datasets/{ds_id}/explore", params=q)
    assert r.status_code == 200, r.text
    return r.json()


def test_explore_profile_extras():
    prof = client.post("/api/examples/titanic").json()["profile"]
    cols = {c["name"]: c for c in prof["columns"]}
    assert cols["fare"]["box"]["outliers"] > 0 and cols["fare"]["box"]["q1"] <= cols["fare"]["box"]["median"] <= cols["fare"]["box"]["q3"]
    assert [v["value"] for v in cols["pclass"]["values"]] == [1, 2, 3]  # 값 종류가 적은 수치형은 값별 개수
    assert "hist_log" not in cols["fare"] and "values" not in cols["fare"]  # 0이 있으면 로그 히스토그램 없음
    pop = next(c for c in client.post("/api/examples/california_housing").json()["profile"]["columns"] if c["name"] == "Population")
    assert pop["hist_log"]["edges"][0] > 0 and sum(pop["hist_log"]["counts"]) == 20640
    sales = client.post("/api/examples/store_sales").json()["profile"]
    assert any(c.get("date_like") for c in sales["columns"])


def test_explore_association_and_relation():
    ds = _load("titanic")
    a = _explore(ds, kind="association", a="survived")
    assert a["target_type"] == "categorical" and a["rows"][0]["feature"] == "sex" and a["rows"][0]["method"] == "V"
    assert all(0 <= r["value"] <= 1 for r in a["rows"]) and all(r["mi"] is not None for r in a["rows"])
    assert "survived" not in {r["feature"] for r in a["rows"]}
    rel = _explore(ds, kind="relation", a="sex", b="survived")
    assert rel["kind"] == "cat_by_class" and sum(map(sum, rel["counts"])) == 891
    rel = _explore(ds, kind="relation", a="age", b="survived")
    assert rel["kind"] == "num_by_class" and len(rel["groups"]) == 2
    assert abs(sum(rel["groups"][0]["density"]) - 1) < 1e-3  # 클래스별 비율 합 = 1
    rel = _explore(ds, kind="relation", a="age", b="fare")
    assert rel["kind"] == "num_num" and rel["trend"] and len(rel["points"]["x"]) == rel["n"] <= 2000
    rel = _explore(ds, kind="relation", a="embarked", b="fare")
    assert rel["kind"] == "target_by_cat" and all(g["box"]["n"] > 0 for g in rel["groups"])
    assert client.get(f"/api/datasets/{ds}/explore", params={"kind": "relation", "a": "nope", "b": "survived"}).status_code == 400


def test_explore_pair_matrix_missing_trend():
    ds = _load("california_housing")
    p = _explore(ds, kind="pair", a="MedInc", b="median_house_value", c="HouseAge")
    assert p["sampled"] and len(p["points"]["x"]) == 2000 and p["color"]["type"] == "numeric" and p["pearson"] > 0.6
    m = _explore(ds, kind="matrix", a="median_house_value")
    k = len(m["columns"])
    assert m["columns"][0] == "median_house_value" and sorted(m["cluster_order"]) == list(range(k))
    assert all(m["matrix"][i][i] == 1 for i in range(k)) and m["matrix"][0][1] == m["matrix"][1][0]
    assert _explore(ds, kind="missing")["columns"] == []
    t = _load("titanic")
    mp = _explore(t, kind="missing")
    assert mp["columns"] == ["age", "embarked"] and sum(x["count"] for x in mp["patterns"]) == 891 and mp["complete_rows"] == 712
    mx = _explore(t, kind="matrix", a="survived")
    assert set(mx["methods"][0][1:]) <= {"η", "V", "r"}  # 범주가 끼면 η·V, 수치끼리는 r
    s = _load("store_sales")
    date = next(c["name"] for c in client.get(f"/api/datasets/{s}").json()["profile"]["columns"] if c.get("date_like"))
    tr = _explore(s, kind="trend", a=date, b="sales")
    assert tr["unit"] and len(tr["x"]) == len(tr["count"]) == len(tr["mean"]) <= 200
    assert client.get(f"/api/datasets/{s}/explore", params={"kind": "trend", "a": "sales"}).status_code == 400


def test_explore_edge_cases():
    import json
    import time as _t

    import numpy as np
    import pandas as pd

    from app import explore as ex

    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"y": rng.normal(size=n), "x": rng.normal(size=n), "c": rng.choice(list("abc"), n), "flag": rng.random(n) > 0.5})
    df.loc[3, "x"] = np.inf
    for tgt in ("y", "c", "flag"):  # inf가 있어도, 불리언 타겟이어도 JSON으로 보낼 수 있어야 함
        json.dumps(ex.association(df, tgt), allow_nan=False)
    json.dumps(ex.assoc_matrix(df, "y"), allow_nan=False)
    with pytest.raises(ex.SpecError):
        ex.pair(df, "x", "x", None)
    # 범주가 아주 많은 잡음 열: 편향 보정 η는 0 가까이
    noise = pd.Series(rng.integers(0, 50, 100).astype(str))
    assert (ex.correlation_ratio(noise, pd.Series(rng.normal(size=100))) or 0) < 0.4  # 보정 전에는 0.6 안팎
    # 날짜처럼 보이지만 날짜가 아닌 값들
    for bad in (["1/2", "3/4", "5/6"], ["1-5", "6-10", "11-15"], ["10.5.1", "2.3.4", "3.1.2"], ["1.2.3"] * 3, ["010-1234-5678"] * 3):
        assert ex.parse_dates(pd.Series(bad * 10)) is None, bad
    for good in (["2023-01-05", "2023-02-07"], ["01/05/2023 10:30", "12/31/2024 08:00"], ["2023.1.5", "2024.12.3"]):
        assert ex.parse_dates(pd.Series(good * 10)) is not None, good
    # 월별 날짜는 월 단위로 묶임 (일 단위로 묶으면 빈 구간만 늘어남)
    m = pd.DataFrame({"d": pd.date_range("2023-01-01", periods=6, freq="MS").strftime("%Y-%m-%d"), "v": range(6)})
    tr = ex.trend(m, "d", "v")
    assert tr["unit"] == "월" and all(v is not None for v in tr["mean"])
    # 프로필은 날짜 열 전체를 파싱하지 않는다 (표본만 확인)
    big = pd.Series(pd.date_range("2020-01-01", periods=100_000, freq="h").strftime("%m/%d/%Y %H:%M"))
    t0 = _t.perf_counter()
    assert ex.parse_dates(big, probe_only=True) is not None
    assert _t.perf_counter() - t0 < 1.0


# ---------------------------------------------------------------- 3단계 모델 진단용 그래프 자료
def _run(example, algo, target, features, hp=None, group=None):
    ds = _load(example)
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": target, "features": features,
                                                "group": group, "hyperparams": hp or {}, "test_size": 0.2, "seed": 42}).json()
    assert exp["status"] == "success", exp.get("error", "") + "\n" + exp.get("log", "")[-3000:]
    return exp["result"]


def _example_run(example):
    body = client.post(f"/api/examples/{example}").json()
    ex = body["example"]
    exp = client.post("/api/experiments", json={"dataset_id": body["profile"]["dataset"]["id"], "algorithm_id": ex["algorithm"],
                                                "target": ex.get("target") or "", "features": ex.get("features") or [], "group": ex.get("group"),
                                                "hyperparams": ex.get("hyperparams") or {}}).json()
    assert exp["status"] == "success", exp.get("error", "") + "\n" + exp.get("log", "")[-3000:]
    return exp["result"]


def test_diagnostic_plots_classification_regression():
    r = _run("titanic", "random_forest", "survived", TITANIC, FAST)
    pr, ps = r["plots"]["pr_curve"], r["plots"]["proba_sample"]
    assert 0 < pr["base_rate"] < 1 and pr["base_rate"] <= pr["ap"] <= 1 and len(pr["precision"]) == len(pr["recall"])
    assert len(ps["y"]) == len(ps["p"]) == ps["n_test"] == r["n_test"] and all(0 <= p <= 1 for p in ps["p"])
    r = _run("iris", "random_forest", "species", IRIS, FAST)
    ps = r["plots"]["proba_sample"]
    assert "pr_curve" not in r["plots"] and len(ps["p"][0]) == 3 and all(abs(sum(row) - 1) < 1e-3 for row in ps["p"])
    r = _run("california_housing", "random_forest", "median_house_value", HOUSING, FAST)
    rf = r["plots"]["residual_by_feature"]
    assert rf and rf[0]["feature"] == r["feature_importance"][0]["feature"] and len(rf[0]["x"]) == len(r["plots"]["residuals"]["residual"])


def test_diagnostic_plots_forecast_survival_cluster():
    f = _example_run("air_passengers")["forecast"]
    d = f["decomp"]
    assert f["resid_pacf"] and len(d["trend"]) == len(d["seasonal"]) == len(f["y"]) and 0 <= d["strength_seasonal"] <= 1
    assert _example_run("nile")["forecast"]["decomp"] is None  # 계절 없음
    s = _example_run("lung_km")["survival"]
    for g in s["groups"]:
        ar = g["at_risk"]
        assert ar["n"][0] == g["n"] and ar["n"] == sorted(ar["n"], reverse=True) and ar["t"][0] == 0
    ds, ex, feats = _example_features("wine")
    r = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "kmeans", "target": "", "features": feats, "hyperparams": {}}).json()["result"]
    sil = r["plots"]["silhouette"]
    assert len(sil["groups"]) == r["metrics"]["n_clusters"] and abs(sil["mean"] - r["metrics"]["silhouette"]) < 1e-6
    assert all(g["values"] == sorted(g["values"], reverse=True) for g in sil["groups"])


# ---------------------------------------------------------------- 4단계 심화 진단 (기본 끔)
@pytest.mark.parametrize("example,algo,target,features", [
    ("titanic", "random_forest", "survived", TITANIC),
    ("iris", "knn", "species", IRIS),
    ("mtcars", "linear_model", "mpg", ["wt", "hp", "cyl"]),
])
def test_deep_diagnostics(example, algo, target, features):
    ds = _load(example)
    body = {"dataset_id": ds, "algorithm_id": algo, "target": target, "features": features, "hyperparams": FAST if algo == "random_forest" else {}}
    plain = client.post("/api/experiments", json=body).json()
    assert plain["status"] == "success" and "explain" not in plain["result"] and not plain["deep"]
    assert "심화 진단" not in plain["code_python"]
    exp = client.post("/api/experiments", json={**body, "deep_diagnostics": True}).json()
    assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
    ex = exp["result"]["explain"]
    assert exp["deep"] == 1 and exp["result"]["metrics"] == plain["result"]["metrics"]  # 진단을 켜도 점수는 같다
    assert {p["feature"] for p in ex["permutation"]} == set(features) and ex["pdp"]
    for d in ex["pdp"]:  # 빈 값이 있는 열(titanic age)도 격자가 실제 값이어야 한다
        assert len(d["grid"]) >= 2 and all(g is not None for g in d["grid"])
        assert len(d.get("average") or []) == len(d["grid"]) or d.get("by_class")
        if d.get("average") and not d["categorical"]:
            assert max(d["average"]) - min(d["average"]) > 0 or example != "titanic"
    if example == "titanic":
        assert len(ex["pdp"]) == 3
    lc = ex["learning_curve"]
    assert 2 <= len(lc["sizes"]) == len(lc["valid_mean"]) <= 5 and None not in lc["valid_mean"] and lc["sizes"] == sorted(lc["sizes"])


def test_deep_diagnostics_ignored_outside_ml():
    ds = _load("mtcars")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "ols", "target": "mpg", "features": ["wt", "hp"],
                                                "hyperparams": {}, "deep_diagnostics": True}).json()
    assert exp["status"] == "success" and not exp["deep"] and "explain" not in exp["result"]


# ---------------------------------------------------------------- 5단계 리포트 내보내기 (HTML / PDF / DOCX)
def test_report_export(tmp_path, monkeypatch):
    import base64
    import io

    from PIL import Image

    from app import settings as app_settings
    monkeypatch.setattr(app_settings, "source_root", lambda: tmp_path)
    ds = _load("titanic")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "random_forest", "target": "survived",
                                                "features": TITANIC, "hyperparams": FAST}).json()
    buf = io.BytesIO()
    Image.new("RGB", (400, 200), "white").save(buf, format="PNG")
    png = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    charts = [{"title": "혼동행렬", "note": "메모", "section": "한눈에 보기", "png": png}] * 2
    for fmt, magic in (("html", b"<!DOCTYPE html>"), ("pdf", b"%PDF"), ("docx", b"PK")):
        res = client.post(f"/api/experiments/{exp['id']}/report", json={"format": fmt, "charts": charts})
        assert res.status_code == 200, res.text
        path = Path(res.json()["path"])
        assert path.parent == tmp_path / "reports" and path.suffix == f".{fmt}"
        assert path.read_bytes().startswith(magic)
    bad = client.post(f"/api/experiments/{exp['id']}/report", json={"format": "exe", "charts": []})
    assert bad.status_code == 400
    bad = client.post(f"/api/experiments/{exp['id']}/report", json={"format": "html", "charts": [{"title": "x", "png": "bm90IHBuZw=="}]})
    assert bad.status_code == 400


def test_report_edge_cases():
    import base64
    import io

    from PIL import Image

    from app import report
    buf = io.BytesIO()
    Image.new("RGB", (300, 900), "white").save(buf, format="PNG")  # 세로로 긴 그림
    png = base64.b64encode(buf.getvalue()).decode()
    exp = {"id": 1, "algorithm_id": "random_forest", "task": "regression", "target": "y\x0b값", "features": ["a<script>"],
           "hyperparams": {}, "status": "failed", "error": "\x1b[31m실패\x1b[0m", "created_at": "2026-12-05T01:00:00",
           "result": {"metrics": {"r2": -0.5}}, "hermes": {"headline": "**R² −0.5** 🎯", "badges": [{"label": "x", "value": "1", "tone": "good' onclick='x"}],
                                                           "results": ["eps ≈ 0.4", "`a**b` **c**"], "tries": ["[🎯 자동 탐색]"]}}
    rep = report.build(exp, "데이터", [{"title": "<b>제목</b>", "note": "n\x00", "png": png}])
    html = report.render(rep, "html").decode()
    assert "<script>" not in html and "&lt;b&gt;제목" in html and "onclick='x" not in html and "2026-12-05 01:00" in html
    assert report.render(rep, "docx").startswith(b"PK")  # 제어 문자가 있어도 워드가 깨지지 않음
    assert report.render(rep, "pdf").startswith(b"%PDF")
    assert report._pdf_text("R² −0.5 ≈ 🎯끝") == "R² -0.5 ~ 끝"
    broken = base64.b64encode(buf.getvalue()[:60]).decode()  # PNG 서명만 맞고 깨진 그림
    with pytest.raises(report.ReportError):
        report.build(exp, "d", [{"title": "t", "png": broken}])
    with pytest.raises(report.ReportError):
        report.build(exp, "d", [{"title": "t", "png": png}] * (report.MAX_CHARTS + 1))


# ---------------------------------------------------------------- 수요예측 (SARIMAX · LightGBM 시차 피처, 영향 변수)
BIKE_EXOG = ["holiday", "workingday", "weather", "temp_c", "humidity", "windspeed_kmh"]


@pytest.mark.parametrize("algo", ["sarimax", "lgbm_demand"])
def test_demand_forecast(algo):
    ds = _load("bike_demand")
    body = {"dataset_id": ds, "algorithm_id": algo, "target": "rentals", "group": "date", "hyperparams": {"horizon": 14}}
    plain = client.post("/api/experiments", json={**body, "features": []}).json()
    exp = client.post("/api/experiments", json={**body, "features": BIKE_EXOG + ["date", "rentals"]}).json()  # 시간·값 열은 빠져야 함
    for e in (plain, exp):
        assert e["status"] == "success", e.get("error", "") + e.get("log", "")[-2000:]
    assert exp["features"] == BIKE_EXOG and plain["features"] == []
    m, fc = exp["result"]["metrics"], exp["result"]["forecast"]
    assert 0 < m["wape"] < 0.3 and m["skill"] > 0.2
    assert m["wape"] < plain["result"]["metrics"]["wape"]  # 날씨·휴일을 쓰면 더 정확해야 한다
    assert fc["period"] == 7 and len(fc["future"]) == 14 and fc["x_future"][0] == "2013-01-01"
    assert all(v >= 0 for v in fc["future_lo"]) and all(lo <= p <= hi for lo, p, hi in zip(fc["future_lo"], fc["future"], fc["future_hi"]))
    assert fc["exog"]["features"] == BIKE_EXOG and "같은 달·같은 요일" in fc["exog"]["assumption"]
    if algo == "sarimax":
        eff = {e["term"]: e for e in fc["exog"]["effects"]}
        assert {"holiday", "workingday", "temp_c"} <= set(eff) and eff["temp_c"]["coef"] > 0  # 따뜻하면 더 많이 빌림
        assert any(t.startswith("weather_") and eff[t]["coef"] < 0 for t in eff)  # 비·눈 오는 날은 줄어듦
        assert fc["interval"] == "model"
    else:
        names = [f["feature"] for f in exp["result"]["feature_importance"]]
        assert "temp_c" in names and any("시점" in n for n in names) and fc["interval"] == "empirical"
    assert any("WAPE" in p for p in exp["hermes"]["results"]) and any("영향 변수" in p for p in exp["hermes"]["results"])


def test_demand_validation():
    ds = _load("bike_demand")
    base = {"dataset_id": ds, "target": "rentals", "group": "date", "hyperparams": {}}
    r = client.post("/api/experiments/preview", json={**base, "algorithm_id": "lgbm_demand", "features": ["date", "weather"]}).json()
    assert 'FEATURES = ["weather"]' in r["code"]["python"] and "LAGS = [1, 2, 3, 7, 14, 28]" in r["code"]["python"]
    # 다른 시계열(ARIMA)은 피처를 보내도 쓰지 않음
    ar = client.post("/api/experiments/preview", json={**base, "algorithm_id": "arima", "features": BIKE_EXOG}).json()
    assert "EXOG" not in ar["code"]["python"]
    # 시차·이동평균 창은 계절 주기에 맞추고 학습 구간의 1/3을 넘지 않음
    from app.codegen import _demand_lags
    assert _demand_lags(7, 600) == ([1, 2, 3, 7, 14, 28], [7, 28])
    assert _demand_lags(12, 60) == ([1, 2, 3, 12], [12]) and _demand_lags(1, 50) == ([1, 2, 3, 6], [3, 6])


def test_demand_future_categories_and_privacy(tmp_path):
    """미래 범주의 원-핫이 학습 기준과 같고, 쉼표 등이 든 범주 이름도 LightGBM이 받으며, 범주 값은 LLM 요약에 들어가지 않는다."""
    import numpy as np
    import pandas as pd

    from app import assistant
    rng = np.random.default_rng(0)
    d = pd.date_range("2022-01-01", periods=420, freq="D")
    # 기준 범주 'A, 맑음'은 드물고, 미래에 가정될 가장 흔한 값은 'B:흐림' → 예전 버그면 미래가 모두 기준 범주로 바뀜
    w = np.where(rng.random(420) < 0.1, "A, 맑음", np.where(rng.random(420) < 0.8, "B:흐림", "C 비"))
    y = 100 + 30 * (d.dayofweek >= 5) + np.select([w == "A, 맑음", w == "B:흐림"], [80, 0], -40) + rng.normal(0, 5, 420)
    text = pd.DataFrame({"day": d.strftime("%Y-%m-%d"), "sales": y.round(1), "weather": w}).to_csv(index=False)
    ds = _upload(tmp_path, "demand_cat.csv", text)["profile"]["dataset"]["id"]
    for algo in ("sarimax", "lgbm_demand"):
        exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "sales", "group": "day",
                                                    "features": ["weather"], "hyperparams": {"horizon": 14, "yearly": False}}).json()
        assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
        fut = np.array(exp["result"]["forecast"]["future"])
        assert 85 < fut.mean() < 130, fut  # 미래는 'B:흐림'(효과 0) 가정 → 약 100~130. 기준 범주(+80)로 잘못 바뀌면 180 근처
        summary = json.dumps(assistant._result_summary(exp["result"]), ensure_ascii=False)
        assert "맑음" not in summary and "흐림" not in summary and "weather" in summary
        if RSCRIPT and algo == "lgbm_demand":  # 쉼표·콜론이 든 원-핫 열 이름도 R이 그대로 읽어 같은 결과
            rr = client.post(f"/api/experiments/{exp['id']}/r").json()
            assert rr["status"] == "success", rr["error"] + rr["log"][-3000:]
            assert rr["comparison"]["verdict"]["level"] == "match", rr["comparison"]["metrics"]



REC_TORCH = ("sasrec", "lightgcn")


@pytest.mark.parametrize("algo", ["popularity", "item_cf", "als", "assoc_rules", "content_based", "user_cf", "ease", "rp3beta",
                                  "bpr", "markov", "hybrid", "sasrec", "lightgcn"])
def test_recommend(algo):
    """온라인 쇼핑몰 예제: 마지막 구매를 숨기고 맞히기. 개인화 모델은 인기 기반보다 나아야 하고, 상품명·고객 ID는 LLM 요약에 없어야 한다."""
    from app import assistant
    if algo in REC_TORCH and not _has_torch():
        pytest.skip("PyTorch 미설치")
    ds = _load("online_retail")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "item", "group": "customer_id",
                                                "features": ["invoice_date"], "hyperparams": {}, "test_size": 0.2, "seed": 42}).json()
    assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
    r, m = exp["result"], exp["result"]["metrics"]
    assert r["task"] == "recommend" and m["n_users"] == 340 and m["n_eval_users"] > 200
    assert 0 < m["precision_at_k"] < 1 and 0 < m["ndcg_at_k"] < 1 and 0 < m["coverage"] <= 1
    rc = r["recommend"]
    assert rc["k"] == 10 and rc["curve"]["k"][0] == 1 and len(rc["examples"]) == 30
    ex = rc["examples"][0]
    assert len(ex["recs"]) == 10 and ex["history"] and ex["truth"]
    assert not set(x["item"] for x in ex["recs"]) & set(ex["history"])  # 이미 산 상품은 추천하지 않음
    if algo == "popularity":
        assert r["baseline"] is None and m["coverage"] < 0.1
    else:
        # SASRec은 사용자 340명 데이터에서는 인기 기반보다 약함(문서화된 약점) — 실행·형식만 확인
        assert m["ndcg_vs_popularity"] > {"als": 0.0, "bpr": 0.0, "lightgcn": 0.0, "sasrec": -0.3}.get(algo, 0.1), m
        assert rc["curve"]["baseline_ndcg"]
    if algo == "assoc_rules":
        assert rc["rules"] and all(x["lift"] > 1 and x["confidence"] >= 0.1 for x in rc["rules"]) and rc["rule_users"] > 0
    if algo in ("item_cf", "content_based", "hybrid", "ease", "rp3beta"):
        assert rc["similar"] and rc["similar"][0]["neighbors"]
    assert "NDCG" in exp["hermes"]["headline"] and exp["hermes"]["results"]
    summary = json.dumps(assistant._result_summary(r), ensure_ascii=False)
    names = {ex["user"]} | set(ex["history"]) | {x["item"] for x in ex["recs"]}
    assert not [n for n in names if n in summary], "상품명·고객 ID가 LLM 요약에 들어감"
    assert "ndcg_at_k" in summary and "top20_share" in summary


def test_recommend_validation():
    ds = _load("online_retail")
    base = {"dataset_id": ds, "algorithm_id": "item_cf", "target": "item", "group": "customer_id", "features": ["invoice_date"]}
    r = client.post("/api/experiments/preview", json=base).json()
    assert "TIME = FEATURES[0]" in r["code"]["python"] and "library(Matrix)" in r["code"]["r"]
    r = client.post("/api/experiments/preview", json={**base, "features": []}).json()
    assert any("무작위" in w for w in r["warnings"])
    for bad, msg in (({"group": "item"}, "사용자 열"), ({"features": ["invoice_date", "quantity"]}, "하나만")):
        r = client.post("/api/experiments/preview", json={**base, **bad})
        assert r.status_code == 400 and msg in r.json()["detail"], r.text
    # 시간 열이 날짜가 아니면 거부
    r = client.post("/api/experiments/preview", json={**base, "features": ["item"], "target": "quantity"})
    assert r.status_code == 400
    # 콘텐츠 기반은 상품 열이 글이어야 함 (숫자 ID 거부)
    r = client.post("/api/experiments/preview", json={**base, "algorithm_id": "content_based", "target": "quantity"})
    assert r.status_code == 400 and "글" in r.json()["detail"], r.text
    # 순서 기반(마르코프·SASRec)은 구매 일시 열이 꼭 있어야 함
    for algo in ("markov", "sasrec"):
        r = client.post("/api/experiments/preview", json={**base, "algorithm_id": algo, "features": []})
        assert r.status_code == 400 and "시간" in r.json()["detail"], r.text
    # 평점 예측: 평점 열은 하나, 수치형
    rb = {**base, "algorithm_id": "bias_baseline"}
    for bad in ([], ["invoice_date"], ["quantity", "unit_price"]):
        r = client.post("/api/experiments/preview", json={**rb, "features": bad})
        assert r.status_code == 400 and "평점 열" in r.json()["detail"], r.text


@pytest.mark.skipif(RSCRIPT is None, reason="R 없음")
@pytest.mark.parametrize("ex,target,group,feats,algo", [
    ("online_retail", "item", "customer_id", ["invoice_date"], "item_cf"),
    ("online_retail", "item", "customer_id", [], "content_based"),
    ("online_retail", "item", "customer_id", ["invoice_date"], "als"),
    ("online_retail", "item", "customer_id", [], "assoc_rules"),
    ("online_retail", "item", "customer_id", ["invoice_date"], "user_cf"),
    ("online_retail", "item", "customer_id", ["invoice_date"], "ease"),
    ("online_retail", "item", "customer_id", ["invoice_date"], "rp3beta"),
    ("online_retail", "item", "customer_id", ["invoice_date"], "bpr"),
    ("online_retail", "item", "customer_id", ["invoice_date"], "markov"),
    ("online_retail", "item", "customer_id", [], "hybrid"),
    ("restaurant_ratings", "restaurant", "user_id", ["rating"], "bias_baseline"),
    ("restaurant_ratings", "restaurant", "user_id", ["rating"], "svd_rating"),
    ("restaurant_ratings", "restaurant", "user_id", ["rating"], "knn_baseline"),
    ("restaurant_ratings", "restaurant", "user_id", ["rating"], "svdpp"),
])
def test_recommend_r_parity(ex, target, group, feats, algo):
    """추천·평점 예측의 R 코드는 같은 숨긴 기록으로 Python과 소수 여러 자리까지 같아야 한다."""
    ds = _load(ex)
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": target, "group": group,
                                                "features": feats, "hyperparams": {}, "test_size": 0.2, "seed": 42}).json()
    assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
    rr = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert rr["status"] == "success", rr["error"] + rr["log"][-3000:]
    cmp_ = rr["comparison"]
    assert cmp_["same_split"] and cmp_["verdict"]["level"] == "match", cmp_["metrics"]


def test_rating_prediction():
    """식당 평점 예제: 숨긴 평점의 RMSE가 전체 평균 예측보다 낮아야 하고, 식당 이름·사용자 ID는 LLM 요약에 없어야 한다."""
    from app import assistant
    ds = _load("restaurant_ratings")
    for algo in ("bias_baseline", "svd_rating", "knn_baseline", "svdpp"):
        exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "restaurant", "group": "user_id",
                                                    "features": ["rating"], "hyperparams": {}, "test_size": 0.2, "seed": 42}).json()
        assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
        r, m = exp["result"], exp["result"]["metrics"]
        assert m["n_test_ratings"] == 232 and m["rmse"] < r["baseline"]["rmse"] and m["skill"] > 0.1, m
        rt = r["rating"]
        assert rt["scale"] == [0, 2] and rt["levels"] == [0, 1, 2] and len(rt["test_pred"]) == 232
        assert all(0 <= p <= 2 for p in rt["test_pred"])
        ex = rt["examples"][0]
        rated = {h["item"] for h in ex["history"]}
        assert ex["recs"] and not rated & {x["item"] for x in ex["recs"]}  # 이미 평점을 준 식당은 추천하지 않음
        assert "RMSE" in exp["hermes"]["headline"] and exp["hermes"]["results"]
        summary = json.dumps(assistant._result_summary(r), ensure_ascii=False)
        names = {ex["user"]} | rated | {x["item"] for x in ex["recs"]} | {x["item"] for x in rt["item_bias"]}
        assert not [n for n in names if n in summary], "식당 이름·사용자 ID가 LLM 요약에 들어감"
        assert "user_bias_sd" in summary


@pytest.mark.skipif(RSCRIPT is None, reason="R 없음")
def test_recommend_r_parity_odd_data():
    """날짜가 ISO 'T' 형식 + 해석 안 되는 값 1개, 평점이 중복된 데이터에서도 R이 Python과 같아야 한다."""
    import pandas as pd
    ex = Path(__file__).resolve().parents[2] / "examples"
    df = pd.read_csv(ex / "online_retail.csv")
    df["invoice_date"] = pd.to_datetime(df["invoice_date"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    df.loc[5, "invoice_date"] = "not a date"
    rt = pd.read_csv(ex / "restaurant_ratings.csv")
    dup = rt.head(40).assign(rating=lambda x: 2 - x["rating"])  # 같은 사용자·식당에 다른 평점
    rt = pd.concat([rt, dup], ignore_index=True)
    for frame, name, target, group, feats, algo in ((df, "odd_retail.csv", "item", "customer_id", ["invoice_date"], "assoc_rules"),
                                                    (rt, "dup_ratings.csv", "restaurant", "user_id", ["rating"], "svd_rating")):
        ds = _upload_df(frame, name)
        exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": target, "group": group,
                                                    "features": feats, "hyperparams": {}, "test_size": 0.2, "seed": 42}).json()
        assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
        rr = client.post(f"/api/experiments/{exp['id']}/r").json()
        assert rr["status"] == "success", rr["error"] + rr["log"][-3000:]
        assert rr["comparison"]["same_split"] and rr["comparison"]["verdict"]["level"] == "match", rr["comparison"]["metrics"]
    assert "중복 평점" in exp["log"]


PANEL_CASES = [("retail_weekly", "lgbm_global", ["region", "item"], {}), ("retail_weekly", "croston", ["region", "item"], {}),
               ("retail_slow_items", "croston", ["item"], {"method": "tsb"}), ("retail_slow_items", "lgbm_global", ["item"], {"objective": "tweedie"})]


@pytest.mark.parametrize("example,algo,keys,hp", PANEL_CASES)
def test_panel_forecast(example, algo, keys, hp):
    """여러 시계열 수요예측: 백테스트·시계열별 결과가 있고, 상품·지역 이름은 LLM 요약에 없어야 한다."""
    from app import assistant
    ds = _load(example)
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "units", "group": "week",
                                                "features": keys, "hyperparams": hp, "test_size": 0.1, "seed": 42}).json()
    assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
    r, m = exp["result"], exp["result"]["metrics"]
    p = r["panel"]
    S = 16 if example == "retail_weekly" else 12
    assert m["n_series"] == S == p["n_series"] == len(p["series"]) and r["n_test"] == p["n_test"] == 10
    assert len(p["backtest"]["wape"]) == p["folds"] == 3 and len(p["backtest"]["by_step"]) == 10
    assert 0 < m["wape"] < 1.5 and m["backtest_wape"] > 0 and m["skill"] > 0, m  # 네 경우 모두 '직전 주기' 단순 예측보다 나음
    s0 = p["series"][0]
    assert len(s0["y"]) == len(p["x"]) == 104 and len(s0["pred"]) == 10 and len(s0["future"]) == len(p["x_future"]) == 12
    assert all(v >= 0 for s in p["series"] for v in s["future"] + s["lo"]) and all(lo <= f <= hi for lo, f, hi in zip(s0["lo"], s0["future"], s0["hi"]))
    assert s0["total"] == max(s["total"] for s in p["series"])  # 판매량 순
    assert sum(p["types"].values()) == S and p["x_future"][0] == "2011-12-05"  # 주 단위 다음 시점
    if algo == "croston":
        assert all(len(set(s["future"])) == 1 for s in p["series"])  # 평평한 예측
    else:
        assert r["feature_importance"] and {f["feature"] for f in r["feature_importance"]} >= {"1시점 전 값", "시계열 번호"}
    assert "WAPE" in exp["hermes"]["headline"] and exp["hermes"]["results"]
    summary = json.dumps(assistant._result_summary(r), ensure_ascii=False)
    names = {s["name"] for s in p["series"]} | {part for s in p["series"] for part in s["name"].split(" · ")}
    assert not [n for n in names if n in summary], "상품·지역 이름이 LLM 요약에 들어감"
    assert "demand_types" in summary and "backtest" in summary


def test_panel_validation():
    """여러 시계열: 시간 열 필수, 나누는 열 2개까지, 중복 (시계열, 시점) 거부, 빈 칸은 0으로 채운다는 경고, 음수 거부."""
    import pandas as pd
    ds = _load("retail_weekly")
    base = {"dataset_id": ds, "algorithm_id": "croston", "target": "units", "hyperparams": {}, "test_size": 0.1, "seed": 42}
    r = client.post("/api/experiments/preview", json={**base, "group": None, "features": ["item"]})
    assert r.status_code == 400 and "시간 열" in r.json()["detail"]
    r = client.post("/api/experiments/preview", json={**base, "group": "week", "features": ["region", "item", "price"]})
    assert r.status_code == 400 and "2개까지" in r.json()["detail"]
    r = client.post("/api/experiments/preview", json={**base, "group": "week", "features": ["item"]})
    assert r.status_code == 400 and "여러 개" in r.json()["detail"]  # 지역을 빼면 같은 주·같은 상품이 두 행
    r = client.post("/api/experiments/preview", json={**base, "group": "week", "features": ["region", "item"]}).json()
    assert "FOLDS = 3" in r["code"]["python"] and "PERIOD = 52" in r["code"]["python"] and "library(lightgbm)" not in r["code"]["r"]
    g = client.post("/api/experiments/preview", json={**base, "algorithm_id": "lgbm_global", "group": "week", "features": ["region", "item"]}).json()
    assert "LAGS = [1, 2, 3, 4, 52]" not in g["code"]["python"] and "LAGS = [1, 2, 3, 4]" in g["code"]["python"]  # 52 > 학습 절반 → 뺌
    assert '"regression_l1"' in g["code"]["python"] and "library(lightgbm)" in g["code"]["r"]
    df = pd.read_csv(Path(__file__).resolve().parents[2] / "examples" / "retail_slow_items.csv")
    sparse = df[df["units"] > 0].reset_index(drop=True)  # 판매 기록만 남은 데이터 → 빈 칸을 0으로 채움
    ds2 = _upload_df(sparse, "sparse_sales.csv")
    w = client.post("/api/experiments/preview", json={**base, "dataset_id": ds2, "group": "week", "features": ["item"]}).json()
    assert any("0으로 채웁니다" in x for x in w["warnings"]), w["warnings"]
    neg = df.copy()
    neg.loc[3, "units"] = -2
    ds3 = _upload_df(neg, "neg_sales.csv")
    r = client.post("/api/experiments/preview", json={**base, "dataset_id": ds3, "group": "week", "features": ["item"]})
    assert r.status_code == 400 and "음수" in r.json()["detail"]


@pytest.mark.skipif(RSCRIPT is None, reason="R 없음")
@pytest.mark.parametrize("example,algo,keys,hp", PANEL_CASES[:3] + [("retail_slow_items", "croston", ["item"], {"method": "croston"})])
def test_panel_r_parity(example, algo, keys, hp):
    """R 버전이 같은 (시계열, 시점) 행렬·달력·백테스트로 같은 지표를 내야 한다."""
    ds = _load(example)
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "units", "group": "week",
                                                "features": keys, "hyperparams": hp, "test_size": 0.1, "seed": 42}).json()
    assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
    rr = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert rr["status"] == "success", rr["error"] + rr["log"][-3000:]
    assert rr["comparison"]["verdict"]["level"] == "match", rr["comparison"]["metrics"]


@pytest.mark.skipif(RSCRIPT is None, reason="R 없음")
def test_panel_time_grid():
    """어느 시계열에도 기록이 없는 주는 판매 0인 시점으로 채우고(시차가 '한 주 전'을 유지), 간격에 안 맞는 날짜는 거부한다.
    월별은 월초·월말 날짜가 섞여도 같은 달로 본다. R도 같은 결과."""
    import pandas as pd
    ex = Path(__file__).resolve().parents[2] / "examples"
    df = pd.read_csv(ex / "retail_weekly.csv")
    gap = df[~df["week"].isin(["2010-03-01", "2011-02-07"])].reset_index(drop=True)  # 두 주가 통째로 빠진 데이터
    ds = _upload_df(gap, "gap_weeks.csv")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "lgbm_global", "target": "units", "group": "week",
                                                "features": ["region", "item"], "hyperparams": {}, "test_size": 0.1, "seed": 42}).json()
    assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
    p = exp["result"]["panel"]
    assert len(p["x"]) == 104 and "2010-03-01" in p["x"] and p["filled"] == 32
    assert all(s["y"][p["x"].index("2010-03-01")] == 0 for s in p["series"])
    rr = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert rr["status"] == "success" and rr["comparison"]["verdict"]["level"] == "match", rr["comparison"]["metrics"]
    off = df.copy()
    off.loc[off["week"] == "2010-03-01", "week"] = "2010-03-03"  # 수요일 -- 주별 격자에 맞지 않음
    r = client.post("/api/experiments/preview", json={"dataset_id": _upload_df(off, "off_grid.csv"), "algorithm_id": "croston", "target": "units",
                                                      "group": "week", "features": ["region", "item"], "hyperparams": {}, "test_size": 0.1})
    assert r.status_code == 400 and "간격이 일정하지" in r.json()["detail"]
    months = pd.date_range("2019-01-01", periods=48, freq="MS")
    mo = pd.DataFrame({"month": [(m + pd.offsets.MonthEnd(0)) if i % 3 == 0 else m for i, m in enumerate(months)],
                       "units": [(i * 7) % 11 + (i % 12) for i in range(48)]})
    mo = mo[mo.index != 20].reset_index(drop=True)
    mo["month"] = mo["month"].dt.strftime("%Y-%m-%d")
    exp = client.post("/api/experiments", json={"dataset_id": _upload_df(mo, "monthly_mixed.csv"), "algorithm_id": "croston", "target": "units",
                                                "group": "month", "features": [], "hyperparams": {}, "test_size": 0.1, "seed": 42}).json()
    assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
    assert len(exp["result"]["panel"]["x"]) == 48 and exp["result"]["panel"]["period"] == 12
    rr = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert rr["status"] == "success" and rr["comparison"]["verdict"]["level"] == "match", rr["comparison"]["metrics"]


@pytest.mark.skipif(RSCRIPT is None, reason="R 없음")
@pytest.mark.parametrize("algo,feats", [("lgbm_demand", BIKE_EXOG), ("lgbm_demand", []), ("sarimax", BIKE_EXOG)])
def test_demand_r_parity(algo, feats):
    """수요예측 R 버전: LightGBM은 Python이 만든 영향 변수 행렬·달력으로 소수 6자리까지 같고,
    SARIMAX는 우도 정의(차분 초기화)가 달라 완전히 같지는 않지만 같은 모형(계수 부호·크기)이어야 한다."""
    ds = _load("bike_demand")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "rentals", "group": "date",
                                                "features": feats, "hyperparams": {}, "test_size": 0.1, "seed": 42}).json()
    assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
    rr = client.post(f"/api/experiments/{exp['id']}/r").json()
    assert rr["status"] == "success", rr["error"] + rr["log"][-3000:]
    cmp = rr["comparison"]
    assert cmp["same_split"]
    if algo == "lgbm_demand":
        assert cmp["verdict"]["level"] == "match" and cmp["agreement"]["forecast_rel_diff"] < 1e-6, cmp["metrics"]
        return
    assert cmp["agreement"]["forecast_rel_diff"] < 0.2 and cmp["agreement"]["same_order"]
    coefs = {c["label"]: (c["python"], c["r"]) for c in cmp["coefficients"]}
    for term in ("temp_c", "humidity", "windspeed_kmh", "weather_약한 비·눈", "ar1", "ma1"):
        py, r = coefs[term]
        assert py * r > 0 and abs(py - r) <= 0.15 * abs(py), (term, py, r)


@pytest.mark.skipif(RSCRIPT is None, reason="R 없음")
def test_demand_r_edge_cases():
    """리뷰에서 R이 멈추던 경우: 'YYYY-MM' 월별 + 기본 SARIMAX, 검증 구간에만 값이 있는 행사 열, 이름이 ar로 시작하는 영향 변수."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(6)
    dm = pd.date_range("2008-01-01", periods=150, freq="MS")
    monthly = pd.DataFrame({"m": dm.strftime("%Y-%m"), "y": 100 + 10 * np.sin(np.arange(150) / 12 * 2 * np.pi) + rng.normal(0, 2, 150)})
    d = pd.date_range("2022-01-01", periods=200, freq="D")
    x = rng.normal(0, 1, 200)
    promo = np.zeros(200)
    promo[-10:] = 1
    daily = pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "y": (100 + 3 * x + 10 * (d.dayofweek >= 5) + rng.normal(0, 2, 200)).round(3),
                          "arrivals": x.round(3), "promo": promo})
    cases = [(monthly, "ym.csv", "m", [], {}), (daily, "promo.csv", "date", ["arrivals", "promo"], {}),
             (daily, "promo.csv", "date", ["arrivals"], {"d": 0, "season": "none", "yearly": False})]
    for frame, name, time_col, feats, hp in cases:
        exp = client.post("/api/experiments", json={"dataset_id": _upload_df(frame, name), "algorithm_id": "sarimax", "target": "y", "group": time_col,
                                                    "features": feats, "hyperparams": hp, "test_size": 0.1, "seed": 42}).json()
        assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
        rr = client.post(f"/api/experiments/{exp['id']}/r").json()
        assert rr["status"] == "success", rr["error"] + rr["log"][-3000:]
        assert rr["comparison"]["agreement"]["forecast_rel_diff"] < 0.05, (name, hp, rr["comparison"]["agreement"])
        if hp.get("d") == 0:  # 상수항은 R의 평균을 statsmodels 기준으로 바꿔 비교 ('arrivals'가 AR 계수로 잘못 섞이지 않아야 함)
            py, r = next((c["python"], c["r"]) for c in rr["comparison"]["coefficients"] if c["label"] == "intercept")
            assert abs(py - r) < 0.02 * abs(py), (py, r)


def test_statistical_outliers():
    """통계적 이상치: 범주형은 빼고 경고, 행마다 '어느 변수 때문에'를 알려 줌. 조합 이상(혈압 칸 바뀜)은 마할라노비스만 잡음. 1차원 MCD도 R과 같음."""
    import pandas as pd
    from app import assistant
    ds, ex, feats = _example_features("health_checkup")
    df = pd.read_csv(Path(__file__).resolve().parents[2] / "examples" / "health_checkup.csv")
    errors = set((df.index[df.entry_error == 1] + 1).tolist())  # 실제 입력 오류 행 (1부터)
    found = {}
    for algo in ("stat_outlier", "mahalanobis"):
        prev = client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": algo, "target": "entry_error",
                                                             "features": feats + ["sex"], "hyperparams": {}}).json()
        assert any("sex" in w for w in prev["warnings"]), prev["warnings"]
        exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "entry_error",
                                                    "features": feats + ["sex"], "hyperparams": {"quantile": 0.999}}).json()
        assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
        r = exp["result"]
        assert all(a["reason"]["feature"] in feats for a in r["top_anomalies"])
        oc = r["plots"]["outlier_columns"]
        assert oc["features"] == feats and sum(oc["high"]) + sum(oc["low"]) >= r["metrics"]["n_anomalies"] * (oc["kind"] == "main")
        out = pd.read_csv(EXPERIMENTS_DIR / f"exp_{exp['id']:05d}" / "output.csv")
        found[algo] = set((out.index[out["이상치"] == 1] + 1).tolist())
        summary = json.dumps(assistant._result_summary(r), ensure_ascii=False)
        assert "P0" not in summary and "outlier_columns" in summary
    # 조합 오류(다른 사람 몸무게·허리둘레)는 마할라노비스만 잡고, 오탐도 적음
    only_m = (errors & found["mahalanobis"]) - found["stat_outlier"]
    assert len(only_m) >= 8 and len(found["mahalanobis"] - errors) < len(found["stat_outlier"] - errors), (len(only_m), found)
    # 수치형 피처가 없으면 바로 알려 줌
    r = client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": "stat_outlier", "target": "", "features": ["sex"]})
    assert r.status_code == 400 and "수치형" in r.json()["detail"]
    if RSCRIPT:  # 변수 하나뿐인 로버스트 추정(정확한 1차원 MCD)도 R과 같은 점수
        exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "mahalanobis", "target": "",
                                                    "features": ["glucose"], "hyperparams": {}}).json()
        rr = client.post(f"/api/experiments/{exp['id']}/r").json()
        assert rr["status"] == "success", rr["error"] + rr["log"][-2000:]
        assert rr["comparison"]["agreement"]["score_rel_diff"] < 1e-6, rr["comparison"]["agreement"]


def test_stl_anomaly(tmp_path, monkeypatch):
    """STL 이상 탐지: 웹 방문자 예제의 사건 14건을 찾고, 값은 LLM 요약에 없으며, 리포트·결과 CSV가 되고, R(stl)과 같은 판정."""
    import pandas as pd
    from app import assistant
    from app import settings as app_settings
    monkeypatch.setattr(app_settings, "source_root", lambda: tmp_path)
    ds = client.post("/api/examples/web_traffic").json()["profile"]["dataset"]["id"]
    ex = next(e for e in client.get("/api/examples").json() if e["id"] == "web_traffic")
    truth = set((pd.read_csv(Path(__file__).resolve().parents[2] / "examples" / "web_traffic.csv").query("incident == 1").index + 1).tolist())
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "stl_anomaly", "target": "visitors", "group": "date",
                                                "features": [], "hyperparams": ex["hyperparams"], "test_size": 0.2}).json()
    assert exp["status"] == "success", exp.get("error", "") + exp.get("log", "")[-2000:]
    r = exp["result"]
    found = {i + 1 for i in r["tsa"]["anomalies"]}
    assert truth <= found and len(found - truth) <= 8, (sorted(truth - found), len(found - truth))
    assert r["tsa"]["period"] == 7 and r["metrics"]["seasonal_strength"] > 0.6 and len(r["tsa"]["x"]) == 731
    assert all(a["row"] in truth for a in r["top_anomalies"][:10])
    assert exp["hermes"]["headline"] and exp["hermes"]["results"]
    summary = json.dumps(assistant._result_summary(r), ensure_ascii=False)
    assert "2023-" not in summary and "2024-" not in summary and str(int(r["tsa"]["y"][0])) not in summary
    out = pd.read_csv(EXPERIMENTS_DIR / f"exp_{exp['id']:05d}" / "output.csv")
    assert out["이상"].sum() == r["metrics"]["n_anomalies"] and {"추세", "계절", "로버스트_z"} <= set(out.columns)
    rep = client.post(f"/api/experiments/{exp['id']}/report", json={"format": "html", "charts": []})
    assert rep.status_code == 200, rep.text
    # 계절 주기를 정할 수 없으면 바로 알려 줌 (시간 열 없음 + 자동)
    bad = client.post("/api/experiments/preview", json={"dataset_id": ds, "algorithm_id": "stl_anomaly", "target": "visitors", "group": None,
                                                         "features": [], "hyperparams": {}})
    assert bad.status_code == 400 and "계절 주기" in bad.json()["detail"]
    if RSCRIPT:
        for hp in (ex["hyperparams"], {"robust": False, "seasonal_window": 8}):  # 짝수 창은 홀수로 올림
            e2 = exp if hp is ex["hyperparams"] else client.post("/api/experiments", json={
                "dataset_id": ds, "algorithm_id": "stl_anomaly", "target": "visitors", "group": "date", "features": [], "hyperparams": hp}).json()
            rr = client.post(f"/api/experiments/{e2['id']}/r").json()
            assert rr["status"] == "success", rr["error"] + rr["log"][-2000:]
            assert rr["comparison"]["verdict"]["level"] == "match", rr["comparison"]["agreement"]


def test_outlier_degenerate_inputs(tmp_path):
    """값 하나가 절반 넘는 열 · 다른 열의 합인 열: 로버스트 마할라노비스는 한국어로 막고, IQR이 0인 열은 경고, 비로버스트는 R과 일치."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(1)
    n = 300
    x, y = rng.normal(size=n), rng.normal(size=n)
    df = pd.DataFrame({"x": x, "y": y, "s": x + y, "w": rng.normal(size=n),
                       "z": np.where(rng.random(n) < .8, 0, rng.integers(1, 5, n)).astype(float)})
    p = tmp_path / "degenerate.csv"
    df.to_csv(p, index=False)
    ds = client.post("/api/datasets", files={"file": ("degenerate.csv", p.read_bytes(), "text/csv")}).json()["profile"]["dataset"]["id"]
    body = {"dataset_id": ds, "algorithm_id": "mahalanobis", "target": None, "hyperparams": {}}
    bad = client.post("/api/experiments/preview", json=body | {"features": ["z", "w"]})
    assert bad.status_code == 400 and "z" in bad.json()["detail"] and "로버스트" in bad.json()["detail"]
    exp = client.post("/api/experiments", json=body | {"features": ["x", "y", "s"]}).json()
    assert exp["status"] == "error" and "공분산을 추정할 수 없습니다" in exp["error"]
    exp = client.post("/api/experiments", json=body | {"features": ["x", "y", "s"], "hyperparams": {"robust": False}}).json()
    assert exp["status"] == "success", exp.get("error")
    warn = client.post("/api/experiments/preview", json=body | {"algorithm_id": "stat_outlier", "features": ["z", "w"]}).json()["warnings"]
    assert any("IQR가 0" in w and "z" in w for w in warn)
    if RSCRIPT:
        rr = client.post(f"/api/experiments/{exp['id']}/r").json()
        assert rr["comparison"]["verdict"]["level"] == "match", rr["comparison"]["agreement"]


def test_data_quality_check_and_clean():
    """데이터 점검: 지저분한 예제의 비정상을 모두 찾고, 정리한 사본은 깨끗하며 성능이 오르고, LLM에는 값이 가지 않는다."""
    from app import assistant
    body = client.post("/api/examples/customer_churn_raw").json()
    ds = body["profile"]["dataset"]["id"]
    assert any("데이터 점검" in p for p in body["hermes"]["points"])
    assert not any(p == "결측치가 없습니다." for p in body["hermes"]["points"])  # 숨은 결측 표기가 있으면 '없다'고 하지 않음
    q = client.get(f"/api/datasets/{ds}/explore", params={"kind": "quality", "a": "churn"}).json()
    found = {(i["id"], tuple(i["columns"])) for i in q["issues"]}
    for want in [("numeric_text", ("age",)), ("numeric_text", ("plan_fee",)), ("sentinel", ("monthly_income",)), ("sentinel", ("days_since_login",)),
                 ("hidden_na", ("age",)), ("hidden_na", ("region",)), ("labels", ("gender",)), ("constant", ("data_source",)),
                 ("duplicates", ()), ("imbalance", ("churn",)), ("leakage", ("cancel_fee_charged",))]:
        assert want in found, (want, found)
    assert not any(i["id"] == "leakage" and i["columns"] != ["cancel_fee_charged"] for i in q["issues"])  # 진짜 피처는 누수로 안 잡힘
    # 타겟 없이도 점검 (불균형·누수만 빠짐)
    q0 = client.get(f"/api/datasets/{ds}/explore", params={"kind": "quality"}).json()
    assert not any(i["id"] in ("imbalance", "leakage") for i in q0["issues"]) and any(i["id"] == "sentinel" for i in q0["issues"])
    # LLM 요약: 종류·열 이름·개수만 (값 예시 '?', '모름', -999 없음)
    ctx = json.dumps(assistant.build_context(ds, {"target": "churn"}, None)["data_quality"], ensure_ascii=False)
    assert "sentinel" in ctx and "'?'" not in ctx and "모름" not in ctx and "-999" not in ctx and "Male" not in ctx
    # 정리한 사본
    fixes = sorted({i["fix"] for i in q["issues"] if i["fix"]})
    res = client.post(f"/api/datasets/{ds}/clean", json={"target": "churn", "fixes": fixes, "missing": "impute_flag"})
    assert res.status_code == 200, res.text
    new = res.json()
    assert new["cleaned"]["n_before"] == 2030 and new["cleaned"]["n_after"] == 2000 and len(new["cleaned"]["log"]) >= 6
    cols = {c["name"]: c for c in new["profile"]["columns"]}
    assert cols["age"]["kind"] == cols["plan_fee"]["kind"] == "numeric" and "data_source" not in cols and "age_결측" in cols
    assert all(c["missing"] == 0 for n, c in cols.items() if n != "churn")
    assert {t["value"] for t in cols["gender"]["top"]} == {"Male", "Female"}
    q2 = client.get(f"/api/datasets/{new['profile']['dataset']['id']}/explore", params={"kind": "quality", "a": "churn"}).json()
    assert {i["id"] for i in q2["issues"] if i["level"] != "info"} <= {"imbalance", "leakage", "outliers"}  # 실제 긴 꼬리는 남는 게 맞음
    # 원본 파일은 그대로
    assert client.get(f"/api/datasets/{ds}/explore", params={"kind": "quality", "a": "churn"}).json()["issues"] == q["issues"]
    feats = body["example"]["features"]
    auc = [client.post("/api/experiments", json={"dataset_id": d, "algorithm_id": "random_forest", "target": "churn", "features": feats,
                                                  "hyperparams": {"n_estimators": 200}}).json()["result"]["metrics"]["roc_auc"]
           for d in (ds, new["profile"]["dataset"]["id"])]
    assert auc[1] > auc[0] + 0.03, auc
    # 잘못된 요청 · 행이 너무 적게 남는 정리
    assert client.post(f"/api/datasets/{ds}/clean", json={"fixes": ["rm_rf"], "missing": "keep"}).status_code == 400
    import pandas as pd
    small = _upload_df(pd.DataFrame({"a": [1, None] * 8, "b": [None, 2] * 8, "y": [0, 1] * 8}), "small.csv")
    r = client.post(f"/api/datasets/{small}/clean", json={"target": "y", "fixes": [], "missing": "drop"})
    assert r.status_code == 400 and "채우기" in r.json()["detail"]


def test_clean_recode_values():
    import pandas as pd
    df = pd.DataFrame({"city": ["Seoul", "서울", "Busan", "부산", "서울", None] * 5, "sex": ["M", "F", "남", "여", "M", "F"] * 5,
                       "x": list(range(30)), "y": [0, 1] * 15})
    ds = _upload_df(df, "recode.csv")
    r = client.post(f"/api/datasets/{ds}/clean", json={"target": "y", "fixes": [], "missing": "keep",
                                                       "recode": {"city": {"Seoul": "서울", "Busan": "부산", "부산": " 부산 "}, "sex": {"M": "남", "F": "여"}}})
    assert r.status_code == 200, r.text
    new = r.json()
    cols = {c["name"]: c for c in new["profile"]["columns"]}
    assert {t["value"]: t["count"] for t in cols["city"]["top"]} == {"서울": 15, "부산": 10} and cols["city"]["missing"] == 5
    assert {t["value"] for t in cols["sex"]["top"]} == {"남", "여"}
    log = " ".join(new["cleaned"]["log"])
    assert "`city`: 값 2종" in log and "`sex`: 값 2종" in log and "Seoul" not in log  # 기록에는 값 자체를 남기지 않음
    for bad, msg in [({"nope": {"a": "b"}}, "없습니다"), ({"x": {"1": "2"}}, "수치 열"), ({"city": {"Seoul": 3}}, "문자열"),
                     ({"city": {"Seoul": "Seoul"}}, "바뀌는 것이 없습니다")]:
        r = client.post(f"/api/datasets/{ds}/clean", json={"target": "y", "fixes": [], "missing": "keep", "recode": bad})
        assert r.status_code == 400 and msg in r.json()["detail"], (bad, r.text)


def test_missing_vs_target_and_leakage_default():
    import numpy as np
    import pandas as pd
    from app import quality
    rng = np.random.default_rng(3)
    n = 1000
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({"y": np.where(y == 1, "yes", "no"), "x": rng.normal(size=n),
                       "income": rng.normal(50, 10, n), "noise": rng.normal(size=n), "closed_at": "2024-01-01"})
    df.loc[(y == 1) & (rng.random(n) < 0.4), "income"] = np.nan  # 이탈한 사람이 소득을 더 많이 비움 (무작위 결측 아님)
    df.loc[rng.random(n) < 0.2, "noise"] = np.nan  # 무작위 결측
    df.loc[y == 0, "closed_at"] = np.nan  # 결과가 나온 뒤에만 채워지는 열
    issues = {i["columns"][0]: i for i in quality.check(df, "y", None, "classification")["issues"] if i["id"] == "missing_target"}
    assert issues["income"]["level"] == "warn" and "yes" in issues["income"]["detail"]
    assert issues["closed_at"]["level"] == "bad"
    assert "noise" not in issues
    # 회귀: 결측 행의 타겟 평균이 크게 다름
    df2 = pd.DataFrame({"t": rng.normal(size=n), "a": rng.normal(size=n)})
    df2.loc[df2["t"] > 0.5, "a"] = np.nan
    assert any(i["id"] == "missing_target" for i in quality.check(df2, "t", None, "regression")["issues"])
    # 리뷰 반영: 회귀의 극단적인 작은 그룹은 '주의'까지만, 다중 분류의 드문 클래스 결측은 '심각'으로 보지 않음, 생존 분석은 건너뜀
    df3 = pd.DataFrame({"t": np.sort(rng.lognormal(0, 1, n)), "a": rng.normal(size=n)})
    df3.loc[df3.index[-12:], "a"] = np.nan
    lv = [i["level"] for i in quality.check(df3, "t", None, "regression")["issues"] if i["id"] == "missing_target"]
    assert lv == [] or lv == ["warn"]
    y3 = rng.choice(["a", "b", "c"], n, p=[0.49, 0.49, 0.02])
    df4 = pd.DataFrame({"y": y3, "x": np.where(y3 == "c", np.nan, 1.0)})
    assert all(i["level"] != "bad" for i in quality.check(df4, "y", None, "classification")["issues"] if i["id"] == "missing_target")
    assert not [i for i in quality.check(df2, "t", None, "survival")["issues"] if i["id"] in ("missing_target", "leakage")]
    # 회귀 타겟과 거의 일직선인 연도 열: 누수 '주의'(자동 제외 대상 아님)
    yr = np.arange(1950, 2050)
    df5 = pd.DataFrame({"year": yr, "pop": 1e6 * 1.02 ** (yr - 1950), "z": rng.normal(size=len(yr))})
    rows = [{"feature": "year", "value": 0.996, "method": "|r|"}]
    lk = [i for i in quality.check(df5, "pop", rows, "regression")["issues"] if i["id"] == "leakage"]
    assert lk and lk[0]["level"] == "warn"
    # 특수 코드(-999)도 빈 칸으로 보고 비교
    df6 = df[["y", "x"]].copy()
    df6["score"] = rng.normal(50, 5, n).round(1)
    df6.loc[(y == 1) & (rng.random(n) < 0.3), "score"] = -999
    assert any(i["id"] == "missing_target" and i["columns"] == ["score"] for i in quality.check(df6, "y", None, "classification")["issues"])
    # LLM 요약에는 클래스 값이 들어가지 않음
    assert "yes" not in str(quality.llm_summary(quality.check(df, "y", None, "classification")))
    # 누수 의심 열: 헤르메스가 기본 제외를 알림 (customer_churn_raw의 사후 기록 열)
    p = client.post("/api/examples/customer_churn_raw").json()
    q = client.get(f"/api/datasets/{p['profile']['dataset']['id']}/explore", params={"kind": "quality", "a": "churn", "b": "classification"}).json()
    assert any(i["id"] == "leakage" and i["columns"] == ["cancel_fee_charged"] for i in q["issues"])
    assert any("누수 의심 열은 피처에서 기본 제외" in x and "cancel_fee_charged" in x for x in p["hermes"]["points"])


def test_data_quality_review_cases():
    """리뷰 지적: 고른 다중 클래스는 불균형 아님 · 회귀 타겟은 불균형 점검 안 함 · 타겟 특수 코드는 알리기만 ·
    날짜 열은 ID가 아님 · 바뀌는 게 없는 정리는 400 · 잘못된 입력 400 · 정리 후 설정 유지."""
    import numpy as np
    import pandas as pd
    ds = client.post("/api/examples/digits").json()["profile"]["dataset"]["id"]
    q = client.get(f"/api/datasets/{ds}/explore", params={"kind": "quality", "a": "digit", "b": "classification"}).json()
    assert not any(i["id"] == "imbalance" for i in q["issues"])
    rng = np.random.default_rng(3)
    n = 300
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"), "x": rng.normal(size=n).round(1),
                       "visits": rng.poisson(1, n).astype(float)})
    df.loc[:5, "visits"] = -999
    dsid = _upload_df(df, "reg.csv")
    q = client.get(f"/api/datasets/{dsid}/explore", params={"kind": "quality", "a": "visits", "b": "regression"}).json()
    ids = {i["id"] for i in q["issues"]}
    assert "imbalance" not in ids and "rare_class" not in ids and "duplicates_id" not in ids and "high_card" not in ids
    sent = next(i for i in q["issues"] if i["id"] == "sentinel")
    assert sent["columns"] == ["visits"] and sent["fix"] is None  # 타겟은 자동 정리하지 않음
    r = client.post(f"/api/datasets/{dsid}/clean", json={"target": "visits", "fixes": ["sentinel"], "missing": "keep"})
    assert r.status_code == 400 and "바뀌는 것이 없습니다" in r.json()["detail"]
    for bad in ({"target": ["x"], "fixes": []}, {"fixes": "hidden_na"}, {"fixes": [], "missing": None}):
        assert client.post(f"/api/datasets/{dsid}/clean", json=bad).status_code == 400, bad
    # 정리 후에도 지금 설정(문제 유형·피처·모델)을 이어 감, 결측 표시 열은 원래 피처를 따라감
    df2 = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "y": rng.integers(0, 2, n)})
    df2.loc[:20, "a"] = np.nan
    df2["a_결측"] = 7  # 같은 이름 열이 이미 있으면 덮어쓰지 않음
    d2 = _upload_df(df2, "keep.csv")
    new = client.post(f"/api/datasets/{d2}/clean", json={"target": "y", "fixes": [], "missing": "impute_flag",
                                                         "keep": {"task": "classification", "features": ["a", "b"], "algorithm": "logistic_regression"}}).json()
    cl = new["cleaned"]
    assert cl["task"] == "classification" and cl["algorithm"] == "logistic_regression" and cl["features"] == ["a", "b", "a_결측2"]
    cols = {c["name"]: c for c in new["profile"]["columns"]}
    assert cols["a_결측"]["stats"]["min"] == 7 and cols["a_결측2"]["stats"]["max"] == 1


def test_local_only_examples(monkeypatch, tmp_path):
    """재배포 금지 예제(local_only)는 데이터 파일이 있을 때만 목록에 나오고, 있으면 기본 설정 그대로 실행된다."""
    from app import datasets
    ids = {e["id"] for e in client.get("/api/examples").json()}
    have = (datasets.EXAMPLES_DIR / "movielens_small.csv").exists()
    assert ("movielens_topk" in ids) == have and ("movielens_rating" in ids) == have
    if have:
        for exid, metric in (("movielens_topk", "ndcg_vs_popularity"), ("movielens_rating", "skill")):
            body = client.post(f"/api/examples/{exid}").json(); ex = body["example"]
            exp = client.post("/api/experiments", json={"dataset_id": body["profile"]["dataset"]["id"], "algorithm_id": ex["algorithm"],
                                                        "target": ex["target"], "group": ex["group"], "features": ex["features"],
                                                        "hyperparams": ex["hyperparams"]}).json()
            assert exp["status"] == "success" and exp["result"]["metrics"][metric] > 0.1, exp.get("error")
    # 파일이 없는 컴퓨터(저장소를 새로 받은 경우)에서는 목록에서 빠짐
    monkeypatch.setattr(datasets, "EXAMPLES_DIR", tmp_path)
    (tmp_path / "catalog.yaml").write_text((Path(__file__).parents[2] / "examples" / "catalog.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    datasets.example_catalog.cache_clear()
    try:
        assert not [e for e in datasets.example_catalog() if e.get("local_only")]
    finally:
        monkeypatch.undo()
        datasets.example_catalog.cache_clear()


def test_assoc_rules_auto_support():
    """최소 지지도가 너무 높아 규칙이 없으면 반씩 낮춰 규칙을 찾고, 낮춘 값과 안내가 나온다 (R도 같은 규칙 수)."""
    ds = _load("online_retail")
    exp = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": "assoc_rules", "target": "item", "group": "customer_id",
                                                "features": ["invoice_date"], "hyperparams": {"min_support": 0.2}}).json()
    assert exp["status"] == "success", exp.get("error")
    rc = exp["result"]["recommend"]
    assert rc["n_rules"] > 0 and rc["support_used"] < 0.2 and rc["basket_size"] > 1.5
    assert any("자동으로 낮췄습니다" in p for p in exp["hermes"]["points"])
    if RSCRIPT:
        rr = client.post(f"/api/experiments/{exp['id']}/r").json()
        assert rr["status"] == "success" and rr["comparison"]["verdict"]["level"] == "match", rr.get("log", "")[-2000:]


def test_svd_factor_regularization():
    """SVD는 취향 축 규제를 편향 규제와 따로 둔다: 축 규제를 아주 크게 하면 편향 모델과 같은 예측이 된다."""
    ds = _load("restaurant_ratings")
    def rmse(algo, hp):
        e = client.post("/api/experiments", json={"dataset_id": ds, "algorithm_id": algo, "target": "restaurant", "group": "user_id",
                                                  "features": ["rating"], "hyperparams": hp, "test_size": 0.2, "seed": 42}).json()
        assert e["status"] == "success", e.get("error")
        return e["result"]["metrics"]["rmse"]
    assert abs(rmse("svd_rating", {"reg_factors": 100}) - rmse("bias_baseline", {})) < 1e-3


@pytest.mark.skipif(sys.platform != "win32", reason="Windows 전용")
def test_engine_watchdog_exits_with_parent():
    """앱(부모) 프로세스가 강제로 끝나면 엔진 감시가 엔진과 그 자식까지 끝낸다 (고아 엔진이 쌓이지 않게)."""
    import subprocess, time
    backend = Path(__file__).parents[1]
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    code = ("import subprocess, sys, time; from app import watchdog; "
            f"watchdog.watch({parent.pid}); "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); time.sleep(120)")
    engine = subprocess.Popen([sys.executable, "-c", code], cwd=backend)
    try:
        time.sleep(3)
        assert engine.poll() is None  # 부모가 살아 있는 동안은 계속 동작
        parent.kill()
        engine.wait(timeout=20)  # 부모가 끝나면 스스로 끝남
    finally:
        for p in (parent, engine):
            if p.poll() is None:
                p.kill()
