"""헤르메스 엔진 API (127.0.0.1 전용)."""

import logging
import asyncio
import re
import json
import os
import shutil
import tempfile
import threading
from datetime import date
from pathlib import Path

from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import assistant, codegen, components, console, datasets, explore, hermes, modelio, providers, rcompare, report, runner, settings, sources, store, watchdog
from .config import EXPERIMENTS_DIR, FRONTEND_DIST, MAX_UPLOAD_MB
from .registry import SpecError, get_algorithm, load_registry

log = logging.getLogger("hermes")
app = FastAPI(title="Hermes Engine", version="0.1.0")
watchdog.start_from_env()  # 데스크톱 앱이 강제로 끝나도 엔진이 남지 않게
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class SameOriginGuard:
    """다른 웹사이트가 사용자 브라우저를 통해 엔진의 변경 요청(실행·콘솔 열기·삭제 등)을 보내지 못하게 한다.

    본문 없는 POST나 폼 전송은 CORS 사전 확인 없이 바로 도착하므로, 출처 헤더를 보고 막는다.
    출처(Origin)가 지금 접속한 주소(Host)와 스킴·호스트·포트까지 똑같을 때만 통과한다 —
    같은 PC의 다른 로컬 서버(Jupyter 등 127.0.0.1의 다른 포트)에서 띄운 페이지도 막는다.
    출처 헤더가 없는 요청(브라우저가 아닌 도구·테스트)은 통과.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in _SAFE_METHODS and scope["path"].startswith("/api/"):
            h = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
            origin = h.get("origin", "")
            bad = h.get("sec-fetch-site", "same-origin") not in ("same-origin", "none")
            if origin and origin.rstrip("/").lower() != f"http://{h.get('host', '')}".lower():
                bad = True
            if bad:
                log.warning("다른 출처의 요청 차단: %s %s (origin=%s)", scope["method"], scope["path"], origin or "-")
                body = json.dumps({"detail": "다른 웹사이트에서 온 요청은 받지 않습니다."}, ensure_ascii=False).encode()
                await send({"type": "http.response.start", "status": 403,
                            "headers": [(b"content-type", b"application/json; charset=utf-8"), (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


app.add_middleware(SameOriginGuard)
# 127.0.0.1 전용 엔진: 다른 호스트 이름으로 들어온 요청(DNS 리바인딩)은 거부한다
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
store.init_db()
datasets.fix_example_paths()


@app.exception_handler(SpecError)
async def spec_error_handler(_: Request, exc: SpecError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def _dataset_or_404(dataset_id: str) -> dict:
    ds = store.get_dataset(dataset_id)
    if not ds:
        raise HTTPException(404, "데이터셋을 찾을 수 없습니다.")
    return ds


# ------------------------------------------------------------------ 기본
@app.get("/api/health")
def health():
    import sys

    return {"status": "ok", "python": sys.version.split()[0], "rscript": runner.find_rscript()}


@app.get("/api/registry")
def registry():
    return {"parts": load_registry()["parts"]}


# ------------------------------------------------------------------ 데이터
@app.get("/api/examples")
def examples():
    return datasets.example_catalog()


def _dataset_payload(ds: dict, target: str | None = None, task: str | None = None) -> dict:
    prof = datasets.profile(ds)
    t = target or prof["suggested_target"]
    if task is None:  # 화면이 처음 고를 문제 유형과 같게 (분류/회귀)
        task = next((c["task"] for c in prof["columns"] if c["name"] == t), None)
    q = explore.explore(ds, "quality", t, task)  # 데이터 점검 (분류·회귀면 화면 카드와 같은 캐시)
    return {"profile": prof, "preview": datasets.preview(ds), "hermes": hermes.dataset_insights(prof, target, task, q)}


@app.post("/api/examples/{example_id}")
def load_example(example_id: str):
    ds = datasets.load_example(example_id)
    ex = next(e for e in datasets.example_catalog() if e["id"] == example_id)
    payload = _dataset_payload(ds, ex["target"], ex["task"])
    payload["example"] = ex
    return payload


@app.post("/api/datasets")
async def upload_dataset(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith((".csv", ".tsv", ".txt")):
        raise HTTPException(400, "CSV 파일만 올릴 수 있습니다.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp_path = Path(tmp.name)
    try:
        size = 0
        with tmp_path.open("wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_MB << 20:
                    raise HTTPException(400, f"파일이 너무 큽니다 (최대 {MAX_UPLOAD_MB}MB).")
                out.write(chunk)
        ds = await asyncio.to_thread(datasets.save_upload, tmp_path, file.filename or "data.csv")
    finally:
        tmp_path.unlink(missing_ok=True)
    return await asyncio.to_thread(_dataset_payload, ds)  # 프로파일·데이터 점검은 몇 초 걸릴 수 있어 다른 요청(취소·대화)을 막지 않게


@app.get("/api/datasets/{dataset_id}")
def get_dataset(dataset_id: str):
    return _dataset_payload(_dataset_or_404(dataset_id))


@app.get("/api/datasets/{dataset_id}/explore")
def explore_dataset(dataset_id: str, kind: str, a: str | None = None, b: str | None = None, c: str | None = None):
    """데이터 탐색 그래프용 집계: association(a=타겟) · relation(a=변수, b=타겟) · pair(a=x, b=y, c=색)
    · trend(a=날짜, b=값) · matrix(a=타겟) · missing. 화면에만 쓰고 LLM에는 보내지 않는다."""
    return explore.explore(_dataset_or_404(dataset_id), kind, a or None, b or None, c or None)  # SpecError → 400 (공통 처리기)


# ------------------------------------------------------------------ 실험
@app.post("/api/experiments/preview")
def preview_code(payload: dict):
    spec = codegen.build_spec(payload)
    return {"code": codegen.generate(spec, store.next_experiment_no()), "warnings": spec.warnings,
            "task": spec.task}


@app.post("/api/experiments")
def run_experiment(payload: dict):
    spec = codegen.build_spec(payload)
    try:
        with runner.exclusive():
            return _run_and_store(spec)
    except runner.Busy:
        raise HTTPException(409, "다른 실행이 진행 중입니다. 끝난 뒤 다시 시도하세요.") from None


@app.post("/api/experiments/tune")
def tune_experiment(payload: dict):
    """하이퍼파라미터 자동 탐색 → 최적값으로 실험 실행. 탐색은 학습 데이터의 교차검증만 쓰고, 테스트 점수는 최종 실험에서 낸다."""
    if runner.busy():
        raise HTTPException(409, "다른 실행이 진행 중입니다. 끝난 뒤 다시 시도하세요.")
    spec = codegen.build_spec(payload)
    try:
        n_iter = int(payload.get("n_iter") or 20)
    except (TypeError, ValueError):
        raise HTTPException(400, "탐색 조합 수는 숫자여야 합니다.") from None
    method = payload.get("method") or "random"
    scoring = payload.get("scoring") or None
    if not isinstance(method, str) or (scoring is not None and not isinstance(scoring, str)):
        raise HTTPException(400, "탐색 방식과 기준 점수는 이름(문자열)이어야 합니다.")
    code = codegen.generate_tune(spec, n_iter, method, bool(payload.get("prune")), scoring, payload.get("search_override") or None)
    with runner.session():  # 탐색과 최종 실행 사이에도 다른 실행을 막고, 중지 요청을 반영한다
        workdir = Path(tempfile.mkdtemp(prefix="tune_", dir=EXPERIMENTS_DIR))
        try:
            run = runner.run_python(code, workdir, Path(spec.dataset["path"]), spec.dataset["file_name"])
            folds = (workdir / "tune_folds.txt").read_text() if (workdir / "tune_folds.txt").exists() else None
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        if run.cancelled or runner.session_cancelled():
            raise HTTPException(409, "실행을 중지했습니다.")
        if not run.ok or not (run.result or {}).get("tuning"):
            raise HTTPException(500, f"자동 탐색 실패: {run.error or '결과가 없습니다'}")
        tuning = {**run.result["tuning"], "n_iter": n_iter, "runtime_sec": round(run.runtime_sec, 2), "code": code}  # method·prune·history·importance 포함
        best = codegen.build_spec({**payload, "hyperparams": tuning["best_params"]})
        if best.algo.get("r_support", True):
            try:  # 같은 후보를 R로 다시 평가하는 코드 (탐색 결과 화면의 [R로 다시 평가]·코드 보기)
                tuning["code_r"] = codegen.generate_r_tune(best, codegen.r_tune_candidates(tuning), tuning["scoring"], tuning.get("folds", 5))
            except (codegen.SpecError, ValueError):
                pass
        if runner.session_cancelled():
            raise HTTPException(409, "실행을 중지했습니다.")
        exp = _run_and_store(best, tuning)
        if folds:
            (EXPERIMENTS_DIR / f"exp_{exp['id']:05d}" / "tune_folds.txt").write_text(folds)
        return exp


@app.post("/api/experiments/{exp_id}/r/tune")
def run_r_tune(exp_id: int):
    """자동 탐색에서 Python이 시험한 후보를 R로 같은 교차검증 조각에서 다시 평가해 순위를 비교한다."""
    if runner.busy():
        raise HTTPException(409, "다른 실행이 진행 중입니다. 끝난 뒤 다시 시도하세요.")
    exp = get_experiment(exp_id)
    t = exp.get("tuning")
    if not t or exp["status"] != "success":
        raise HTTPException(400, "자동 탐색으로 실행한 실험만 R로 다시 평가할 수 있습니다.")
    algo = get_algorithm(exp["algorithm_id"])
    if not algo.get("r_support", True):
        raise HTTPException(400, "이 모델은 Python 전용이라 R 코드가 없습니다.")
    ds = _dataset_or_404(exp["dataset_id"])
    imp = exp.get("impute") or "median"
    spec = codegen.build_spec({"dataset_id": exp["dataset_id"], "algorithm_id": exp["algorithm_id"], "target": exp["target"],
                               "task": exp["task"], "features": exp["features"], "hyperparams": exp["hyperparams"],
                               "test_size": exp["test_size"], "seed": exp["seed"], "impute": imp.split("+")[0], "missing_flag": "+flag" in imp})
    cands = codegen.r_tune_candidates(t)
    try:
        code = codegen.generate_r_tune(spec, cands, t["scoring"], t.get("folds", 5))
    except ValueError as e:  # 템플릿 구획을 못 찾는 등 (SpecError도 ValueError)
        raise HTTPException(400, f"R 탐색 코드를 만들 수 없습니다: {e}") from None
    exp_dir = EXPERIMENTS_DIR / f"exp_{exp_id:05d}"
    with runner.session():
        run = runner.run_r(code, exp_dir / "r_tune", Path(ds["path"]), ds["file_name"], exp_dir / "test_rows.txt", exp_dir / "tune_folds.txt")
        if run.cancelled or runner.session_cancelled():
            raise HTTPException(409, "실행을 중지했습니다.")
    tr = (run.result or {}).get("tune_r") or {}
    rows, out = [], {"status": "success" if run.ok and tr else "error", "error": run.error,
                     # Halving은 Python 점수가 단계별 부분 행·자체 조각이라 '같은 조각'이 아님
                     "same_folds": bool(tr.get("same_folds")) and t.get("method") != "halving",
                     "runtime_sec": round(run.runtime_sec, 2), "created_at": store.now(),
                     "log": run.stdout[-20000:] + ("\n--- stderr ---\n" + run.stderr[-5000:] if run.stderr.strip() else "")}
    if out["status"] == "success":
        r = run.result["tune_r"]
        rows = [{**c, "r": r["mean"][i], "r_sd": r["sd"][i]} for i, c in enumerate(cands)]
        try:  # 설명용 부가 정보라 실패해도 R 결과는 저장
            extra = codegen.r_tune_ignored(spec, cands)
        except Exception:  # noqa: BLE001
            extra = {}
        out.update(rows=rows, **_rank_agreement(rows), **extra)
    elif not out["error"]:
        out["error"] = "R 결과가 없습니다."
    store.set_tuning(exp_id, {**t, "r": out, "code_r": code})
    return out


def _rank_agreement(rows: list[dict]) -> dict:
    """Python·R 점수의 순위 상관(스피어만)과 최적 후보가 같은지."""
    both = [x for x in rows if x["python"] is not None and x["r"] is not None]
    if len(both) < 2:
        return {"spearman": None, "same_best": None}
    import scipy.stats as st

    rho = st.spearmanr([x["python"] for x in both], [x["r"] for x in both]).statistic
    bp, br = max(range(len(both)), key=lambda i: both[i]["python"]), max(range(len(both)), key=lambda i: both[i]["r"])
    if both[bp]["r"] >= both[br]["r"] - 1e-12:  # R 점수가 같으면(동점) Python 최적 후보도 R 최적
        br = bp
    return {"spearman": None if rho != rho else float(rho), "same_best": bp == br,
            "r_best_index": rows.index(both[br])}


def _run_and_store(spec: codegen.Spec, tuning: dict | None = None) -> dict:
    exp_no = store.next_experiment_no()
    code = codegen.generate(spec, exp_no)
    workdir = Path(tempfile.mkdtemp(prefix=f"exp{exp_no}_", dir=EXPERIMENTS_DIR))
    run = runner.run_python(code["python"], workdir, Path(spec.dataset["path"]), spec.dataset["file_name"])
    if run.cancelled:  # 중지한 실험은 기록하지 않는다
        shutil.rmtree(workdir, ignore_errors=True)
        raise HTTPException(409, "실행을 중지했습니다.")
    (workdir / "experiment.R").write_text(code["r"], encoding="utf-8")
    try:
        commentary = hermes.explain(spec, run.result, tuning) if run.ok else hermes.explain_error(run.error or "")
    except Exception:  # noqa: BLE001 -- 일부 지표가 NaN(데이터가 너무 작거나 상수 열)이면 해설만 생략
        commentary = {"points": ["일부 지표를 계산할 수 없어(데이터가 너무 작거나 값이 일정한 열) 해설을 만들지 못했습니다."],
                      "suggestions": ["행 수를 늘리거나 값이 일정한 열을 피처에서 빼 보세요."], "v": hermes.VERSION}
    exp_id = store.insert_experiment(
        dataset_id=spec.dataset["id"], algorithm_id=spec.algo["id"], part=spec.algo["part"], task=spec.task,
        target=spec.target, features=spec.features, group_col=spec.group, hyperparams=spec.hyperparams,
        test_size=spec.test_size, seed=spec.seed, cv_folds=spec.cv_folds, deep=int(spec.deep), impute=spec.impute + ("+flag" if spec.flag_cols else ""), status="success" if run.ok else "error", error=run.error,
        result=run.result, code_python=code["python"], code_r=code["r"], hermes=commentary,
        log=run.stdout + ("\n--- stderr ---\n" + run.stderr if run.stderr.strip() else ""),
        runtime_sec=round(run.runtime_sec, 2), tuning=tuning,
    )
    final_dir = EXPERIMENTS_DIR / f"exp_{exp_id:05d}"
    shutil.rmtree(final_dir, ignore_errors=True)
    workdir.rename(final_dir)
    exp = store.get_experiment(exp_id)
    exp["has_model"] = modelio.has_model(exp_id)
    exp["saved_files"] = sources.save(spec.algo["id"], spec.dataset, code, Path(spec.dataset["path"]))
    return exp


@app.post("/api/experiments/{exp_id}/r")
def run_r_compare(exp_id: int):
    """생성된 R 코드를 실제로 실행해 Python 결과와 비교한다."""
    if runner.busy():
        raise HTTPException(409, "다른 실행이 진행 중입니다. 끝난 뒤 다시 시도하세요.")
    exp = get_experiment(exp_id)
    if exp["status"] != "success" or not exp["result"]:
        raise HTTPException(400, "Python 실행이 실패한 실험은 R과 비교할 수 없습니다.")
    if not get_algorithm(exp["algorithm_id"]).get("r_support", True):
        raise HTTPException(400, "이 모델은 Python 전용이라 R 코드가 없습니다.")
    if "Python 전용 모델이라" in (exp["code_r"] or "")[:200]:
        raise HTTPException(400, "이 실험은 이 모델의 R 버전이 생기기 전에 만들어져 R 코드가 없습니다. 같은 설정으로 다시 실행한 뒤 비교하세요.")
    ds = _dataset_or_404(exp["dataset_id"])
    algo = get_algorithm(exp["algorithm_id"])
    exp_dir = EXPERIMENTS_DIR / f"exp_{exp_id:05d}"
    test_rows = exp_dir / "test_rows.txt"
    code = exp["code_r"] + codegen.r_result_footer(exp["algorithm_id"], exp["task"])
    run = runner.run_r(code, exp_dir / "r", Path(ds["path"]), ds["file_name"], test_rows, exp_dir / "cv_folds.txt")
    if run.cancelled:
        raise HTTPException(409, "실행을 중지했습니다.")
    r_run = {
        "status": "success" if run.ok else "error",
        "error": run.error,
        "result": run.result,
        # 가설검정은 데이터를 나누지 않으므로 항상 같은 데이터로 비교
        "comparison": rcompare.compare(algo, exp["result"], run.result,
                                       test_rows.exists() or algo["input_mode"] in ("group", "unsupervised", "timeseries", "survival"),
                                       rcompare.read_labels(exp_dir / (f := "embedding.txt" if exp["task"] == "reduction" else "labels.txt"),
                                                            exp_dir / "r" / f, "anomaly" if algo["template"] == "ts_anomaly" else exp["task"]))
        if run.ok else None,
        "log": run.stdout + ("\n--- stderr ---\n" + run.stderr if run.stderr.strip() else ""),
        "runtime_sec": round(run.runtime_sec, 2),
        "created_at": store.now(),
    }
    store.set_r_run(exp_id, r_run)
    return r_run


@app.get("/api/run/progress")
def run_progress():
    """실행 중인 실험(Python 또는 R)의 진행률·현재 단계."""
    return runner.progress()


@app.post("/api/experiments/cancel")
def cancel_experiment():
    return {"cancelled": runner.cancel()}


@app.get("/api/experiments")
def list_experiments(dataset_id: str | None = None):
    return store.list_experiments(dataset_id)


@app.get("/api/experiments/{exp_id}")
def get_experiment(exp_id: int):
    exp = store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(404, "실험을 찾을 수 없습니다.")
    if exp["status"] == "success" and exp["result"] and (exp["hermes"] or {}).get("v") != hermes.VERSION:
        _refresh_commentary(exp)
    exp["has_model"] = modelio.has_model(exp_id)
    return exp


def _refresh_commentary(exp: dict) -> None:
    """예전 형식 해설만 있는 실험은 저장된 결과로 새 형식 해설을 다시 만든다 (재실행 없음, 수치는 그대로)."""
    # 데이터셋을 다시 읽지 않는다: 실행 당시 저장된 설정(피처·하이퍼파라미터)으로만 해설을 만든다
    try:
        spec = codegen.Spec(
            dataset={"id": exp["dataset_id"]}, algo=get_algorithm(exp["algorithm_id"]), task=exp["task"],
            target=exp["target"], features=exp["features"] or [], group=exp["group_col"],
            hyperparams=exp["hyperparams"] or {}, test_size=exp["test_size"] or 0.2, seed=exp["seed"] or 42,
            cv_folds=exp["cv_folds"] or 0, impute=(exp.get("impute") or "median").split("+")[0],
            flag_cols=["(표시)"] if "+flag" in (exp.get("impute") or "") else [])
        exp["hermes"] = hermes.explain(spec, exp["result"], exp.get("tuning"))
    except Exception:  # noqa: BLE001 -- 예전 결과 형식 등: 기존 해설을 그대로 보여 주고, 다시 시도하지 않게 버전만 찍는다
        log.exception("실험 %s 해설 재생성 실패", exp["id"])
        exp["hermes"] = {**(exp["hermes"] or {"points": [], "suggestions": []}), "v": hermes.VERSION}
    store.set_hermes(exp["id"], exp["hermes"])


# ------------------------------------------------------------------ 비지도학습 결과 (군집 번호·이상 점수를 붙인 데이터)
def _output_csv(exp_id: int) -> Path:
    path = EXPERIMENTS_DIR / f"exp_{exp_id:05d}" / "output.csv"
    if not path.exists():
        raise HTTPException(404, "이 실험에는 저장할 결과 데이터가 없습니다 (군집·이상치 탐지·차원축소·시계열 이상 탐지 실험만 해당).")
    return path


@app.post("/api/experiments/{exp_id}/output/save")
def save_output(exp_id: int):
    """원래 데이터 + 군집 번호(또는 이상치 표시·점수) CSV를 소스 폴더\results\날짜에 저장."""
    exp = get_experiment(exp_id)
    src = _output_csv(exp_id)
    ds = store.get_dataset(exp["dataset_id"])
    folder = settings.source_root() / "results" / date.today().isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{exp['algorithm_id']}_{sources.data_name(ds) if ds else exp['dataset_id']}_exp{exp_id}"
    dest, i = folder / f"{stem}.csv", 2
    while dest.exists():
        dest, i = folder / f"{stem}_{i}.csv", i + 1
    shutil.copyfile(src, dest)
    return {"path": str(dest)}


@app.post("/api/datasets/{dataset_id}/clean")
def clean_dataset(dataset_id: str, body: dict):
    """데이터 점검에서 고른 정리를 적용한 사본을 새 데이터셋으로 등록해 바로 불러온다 (원본 파일은 그대로).
    keep: 화면의 지금 설정(타겟·문제 유형·피처·모델) — 새 데이터셋에서도 그대로 이어 간다."""
    from . import quality
    ds = _dataset_or_404(dataset_id)
    target, fixes, missing, keep = body.get("target"), body.get("fixes"), body.get("missing", "keep"), body.get("keep") or {}
    if target is not None and not isinstance(target, str):
        raise HTTPException(400, "target은 열 이름(문자열)이어야 합니다.")
    if not isinstance(fixes, list) or not all(isinstance(f, str) for f in fixes) or not isinstance(missing, str) or not isinstance(keep, dict):
        raise HTTPException(400, "fixes는 정리 항목 이름 목록, missing은 결측 처리 방식 이름이어야 합니다.")
    unsup = keep.get("task") in ("clustering", "anomaly", "reduction")
    src_df = datasets.read_dataset(ds)
    try:
        df, log = quality.clean(src_df, fixes, missing, target or None, drop_target_na=not unsup, recode=body.get("recode"))
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    if not log or df.equals(src_df):  # 값 바꾸기가 하나도 맞지 않은 경우 등
        raise HTTPException(400, "고른 정리로 바뀌는 것이 없습니다. 원본을 그대로 쓰면 됩니다." + (" (" + " / ".join(log) + ")" if log else ""))
    if len(df) < 10:
        raise HTTPException(400, f"정리하고 나니 행이 {len(df)}개뿐입니다. 빈 칸이 있는 행 지우기 대신 채우기를 골라 보세요.")
    if df.shape[1] < 2:
        raise HTTPException(400, "정리하고 나니 열이 하나뿐입니다. '값이 하나뿐인 열 빼기'를 끄고 다시 해 보세요.")
    stem = re.sub(r"( \(정리\))+$", "", Path(ds["name"]).stem)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "clean.csv"
        df.to_csv(src, index=False, encoding="utf-8-sig")
        new = datasets.save_upload(src, f"{stem} (정리).csv")
    task = keep.get("task") if isinstance(keep.get("task"), str) else None
    payload = _dataset_payload(new, target if target in df.columns else None, task if task in ("classification", "regression") else None)
    feats = [f for f in keep.get("features") or [] if isinstance(f, str) and f in df.columns]
    added = [str(c) for c in df.columns if c not in src_df.columns]  # 정리가 새로 만든 '_결측' 표시 열은 원래 피처를 따라감
    feats += [c for c in added if any(c.startswith(f"{f}_결측") for f in feats)]
    payload["cleaned"] = {"from": ds["name"], "log": log, "n_before": int(ds.get("n_rows") or 0), "n_after": int(len(df)),
                          "target": target if target in df.columns else None, "task": task, "features": feats,
                          "algorithm": keep.get("algorithm") if isinstance(keep.get("algorithm"), str) else None}
    return payload


@app.post("/api/experiments/{exp_id}/output/dataset")
def output_as_dataset(exp_id: int):
    """결과 데이터를 새 데이터셋으로 등록해 바로 불러온다 (예: 군집 번호를 타겟으로 지도학습)."""
    exp = get_experiment(exp_id)
    src = _output_csv(exp_id)
    ds = store.get_dataset(exp["dataset_id"])
    base = (ds or {}).get("name") or "data"
    name = f"{base} + {get_algorithm(exp['algorithm_id'])['name']} 결과 (실험 #{exp_id}).csv"
    new = datasets.save_upload(src, name)
    payload = _dataset_payload(new)
    fe = {"id": exp_id, "task": exp["task"], "column": "이상치" if exp["task"] == "anomaly" else "이상" if (exp["result"] or {}).get("tsa") else "군집", "features": exp["features"]}
    if exp["task"] == "reduction":  # 줄인 차원(PC1… 등)을 피처로, 정답 비교 열이 있으면 그것을 타겟으로 지도학습
        fe |= {"column": "", "components": (exp["result"].get("reduction") or {}).get("columns", []), "reference": exp["target"] or ""}
    payload["from_experiment"] = fe
    return payload


# ------------------------------------------------------------------ 모델 저장 · 예측
@app.post("/api/experiments/{exp_id}/model/export")
def export_model(exp_id: int):
    """학습된 모델(+예측 스크립트·설명서)을 zip으로 소스 폴더\\models에 저장."""
    exp = get_experiment(exp_id)
    ds = store.get_dataset(exp["dataset_id"])
    return {"path": modelio.export(exp, ds)}


@app.post("/api/experiments/{exp_id}/predict")
async def predict_new(exp_id: int, file: UploadFile = File(...)):
    """새 CSV를 올리면 이 실험의 모델로 예측해 결과 CSV를 저장하고 미리보기를 돌려준다."""
    exp = get_experiment(exp_id)
    if not (file.filename or "").lower().endswith((".csv", ".tsv", ".txt")):
        raise HTTPException(400, "CSV 파일만 올릴 수 있습니다.")
    try:
        with runner.exclusive():  # 예측하는 동안 실험 실행·다른 예측은 막는다
            return await _predict_upload(exp, file)
    except runner.Busy:
        raise HTTPException(409, "다른 실행이 진행 중입니다. 끝난 뒤 다시 시도하세요.") from None


async def _predict_upload(exp: dict, file: UploadFile) -> dict:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp_path = Path(tmp.name)
    try:
        size = 0
        with tmp_path.open("wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_MB << 20:
                    raise HTTPException(400, f"파일이 너무 큽니다 (최대 {MAX_UPLOAD_MB}MB).")
                out.write(chunk)
        enc, sep = datasets.sniff(tmp_path)
        return await asyncio.to_thread(modelio.predict, exp, tmp_path, file.filename or "data.csv", enc, sep)
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/open-folder")
def open_folder(payload: dict):
    modelio.open_folder(str(payload.get("path") or ""))
    return {"ok": True}


@app.get("/api/components")
def components_status():
    """선택 설치 구성요소(PyTorch 등)의 설치 상태."""
    return components.status()


@app.post("/api/components/{cid}/install")
def components_install(cid: str):
    """선택 설치 구성요소를 헤르메스 전용 Python 환경에 설치한다 (백그라운드, 상태는 GET /api/components)."""
    return components.start_install(cid)


@app.post("/api/experiments/{exp_id}/rstudio")
def open_rstudio(exp_id: int):
    """실험 R 코드를 RStudio 프로젝트로 연다."""
    exp = get_experiment(exp_id)
    return console.open_rstudio(exp, _dataset_or_404(exp["dataset_id"]))


@app.post("/api/experiments/{exp_id}/console/{lang}")
def open_console(exp_id: int, lang: str):
    """실험 코드를 새 콘솔 창(Python 또는 R)에서 실행한다."""
    exp = get_experiment(exp_id)
    return console.launch(exp, _dataset_or_404(exp["dataset_id"]), lang)


@app.post("/api/experiments/{exp_id}/report")
def export_report(exp_id: int, payload: dict):
    """그래프(화면에서 찍은 PNG) · 지표 · 헤르메스 해설을 HTML / PDF / DOCX 한 파일로 <소스 폴더>/reports 에 저장."""
    exp = get_experiment(exp_id)
    fmt = str(payload.get("format") or "html")
    if fmt not in report.FORMATS:
        raise HTTPException(400, "형식은 html, pdf, docx 중 하나여야 합니다.")
    ds = store.get_dataset(exp["dataset_id"])
    try:
        rep = report.build(exp, sources.data_name(ds) if ds else exp["dataset_id"], payload.get("charts") or [])
        data = report.render(rep, fmt)
    except report.ReportError as e:
        raise HTTPException(400, str(e)) from None
    return {"path": str(report.save(exp_id, fmt, data))}


@app.get("/api/experiments/{exp_id}/code/{lang}")
def download_code(exp_id: int, lang: str):
    exp = get_experiment(exp_id)
    if lang not in ("python", "r"):
        raise HTTPException(400, "lang은 python 또는 r 입니다.")
    ext = "py" if lang == "python" else "R"
    return PlainTextResponse(
        exp[f"code_{lang}"],
        headers={"Content-Disposition": f'attachment; filename="hermes_exp{exp_id}.{ext}"'},
    )


# ------------------------------------------------------------------ 헤르메스 대화 (Claude Code)
@app.get("/api/assistant/status")
def assistant_status(refresh: bool = False):
    return assistant.status(force=refresh)


@app.post("/api/assistant/model")
def assistant_model(payload: dict):
    """헤르메스 대화에 쓸 AI 제공자·모델 선택 (설정에 저장)."""
    return assistant.select(str(payload.get("provider") or ""), payload.get("model"))


@app.post("/api/assistant/chat")
async def assistant_chat(payload: dict, request: Request):
    message = str(payload.get("message") or "").strip()
    if not message:
        raise HTTPException(400, "질문을 입력하세요.")
    if len(message) > 8000:
        raise HTTPException(400, "질문이 너무 깁니다 (8000자 이하).")
    _dataset_or_404(str(payload.get("dataset_id")))
    exp_id = payload.get("experiment_id")
    gen_args = (message, str(payload["dataset_id"]), payload.get("current") or {},
                int(exp_id) if exp_id else None, payload.get("session_id"))
    stop = threading.Event()
    events = assistant.stream_chat(*gen_args, stop)
    first = await asyncio.to_thread(next, events, None)  # 시작 오류(SpecError 등)는 일반 HTTP 오류로

    async def body():
        try:
            if first is not None and first["type"] != "ping":
                yield json.dumps(first, ensure_ascii=False) + "\n"
            while True:
                if await request.is_disconnected():  # 사용자가 [중지]를 누르면 CLI 프로세스도 종료
                    stop.set()
                    break
                ev = await asyncio.to_thread(next, events, None)
                if ev is None:
                    break
                if ev["type"] != "ping":
                    yield json.dumps(ev, ensure_ascii=False) + "\n"
        finally:
            stop.set()
            await asyncio.to_thread(events.close)

    return StreamingResponse(body(), media_type="application/x-ndjson")


@app.get("/api/assistant/history")
def assistant_history(dataset_id: str):
    h = store.latest_chat(dataset_id)
    labels: dict = {}
    for m in h["messages"]:
        if m["role"] == "assistant":
            key = (m.get("provider") or "claude", m.get("model") or "")
            if key not in labels:
                labels[key] = providers.label(*key) if m.get("provider") else "Claude"
            m["model_label"] = labels[key]
    prov, _ = assistant.current()
    if h["session_id"] and store.chat_session_provider(h["session_id"]) != prov.id:
        last = next((m["model_label"] for m in reversed(h["messages"]) if m.get("model_label")), "다른 AI")
        h["other_provider"] = last  # 화면에는 보여 주되 이어 가지는 않는다
    return h


@app.post("/api/assistant/applied")
def assistant_applied(payload: dict):
    store.set_chat_applied(int(payload["message_id"]), int(payload["index"]))
    return {"ok": True}


# ------------------------------------------------------------------ 설정
@app.get("/api/settings")
def get_settings():
    return settings.describe()


@app.put("/api/settings")
def put_settings(payload: dict):
    payload = {k: v for k, v in (payload or {}).items() if not k.startswith("assistant_")}  # AI 선택은 /api/assistant/model로
    return settings.update(payload)


@app.post("/api/settings/open-folder")
def open_source_folder():
    folder = settings.source_root()
    folder.mkdir(parents=True, exist_ok=True)
    if hasattr(os, "startfile"):
        os.startfile(folder)  # 탐색기로 열기 (Windows)
    return {"opened": str(folder)}


@app.post("/api/settings/pick-folder")
def pick_source_folder(payload: dict | None = None):
    """폴더 선택 창 — 사용자가 고를 때까지 기다린다 (취소 시 path=null)."""
    return {"path": settings.pick_folder((payload or {}).get("initial"))}


# ------------------------------------------------------------------ UI (빌드된 정적 파일)
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = (FRONTEND_DIST / path).resolve()
        if path and FRONTEND_DIST.resolve() in f.parents and f.is_file():
            return FileResponse(f)
        return FileResponse(FRONTEND_DIST / "index.html")
