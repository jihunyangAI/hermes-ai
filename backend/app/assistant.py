"""헤르메스 대화: 사용자 PC에 설치·로그인된 Claude Code CLI(`claude -p`)를 호출한다 (기획서 9.5, D5).

- 원본 데이터 행은 보내지 않는다. 스키마·요약 통계·결과 JSON·실험 기록만 컨텍스트로 넘긴다.
- 파일·명령 도구는 끄고 WebSearch/WebFetch만 허용한다 (레퍼런스 검색용).
- 답변 끝의 ```hermes-actions``` 블록은 레지스트리로 검증한 것만 [적용] 버튼으로 내보낸다.
"""

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import codegen, datasets, store
from .config import DATA_DIR
from .registry import SpecError, get_algorithm, load_registry, resolve_hyperparams

MODEL = os.environ.get("HERMES_CLAUDE_MODEL", "sonnet")
TIMEOUT_SEC = int(os.environ.get("HERMES_CLAUDE_TIMEOUT", "300"))
WORK_DIR = DATA_DIR / "assistant"  # CLI의 작업 폴더 (프로젝트 CLAUDE.md·설정이 섞이지 않도록 분리)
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
   - hyperparams는 기본값에서 바꿀 것만 적는다. 행이 적으면(수천 행 이하) cv_folds 5를 권한다.
   - model_advice: 이 데이터·목표에 **쓸 수는 있지만 의미가 적은** 알고리즘마다 not_recommended를, 시나리오에 쓴 알고리즘에 recommended를 단다.
     이유는 목표와 연결해 한 문장으로. 데이터 형식상 아예 못 쓰는 알고리즘은 앱이 이미 막으므로 적지 않아도 된다."""


# ---------------------------------------------------------------- Claude Code CLI 탐지
def claude_cmd() -> list[str] | None:
    if p := os.environ.get("HERMES_CLAUDE_BIN"):
        return [p]
    if p := shutil.which("claude"):
        return [p]
    for cand in (Path.home() / ".local" / "bin" / "claude.exe", Path.home() / ".local" / "bin" / "claude"):
        if cand.exists():
            return [str(cand)]
    return None


def _env() -> dict:
    # 헤르메스용 호출에는 사용자의 OMC 훅·플러그인이 끼어들지 않게 한다
    return {**os.environ, "DISABLE_OMC": "1", "PYTHONIOENCODING": "utf-8"}


_status_cache: tuple[float, dict] | None = None


def status(force: bool = False) -> dict:
    """설치·로그인 여부. `claude auth status`는 1~2초 걸리므로 60초 캐시."""
    global _status_cache
    if _status_cache and not force and time.time() - _status_cache[0] < 60:
        return _status_cache[1]
    cmd = claude_cmd()
    if not cmd:
        res = {"available": False, "logged_in": False, "reason": "not_installed"}
    else:
        try:
            out = subprocess.run(cmd + ["auth", "status"], capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", timeout=20, env=_env(), creationflags=_FLAGS)
            info = json.loads(out.stdout or "{}")
            logged = bool(info.get("loggedIn"))
            res = {"available": True, "logged_in": logged, "auth_method": info.get("authMethod"),
                   "reason": None if logged else "not_logged_in"}
        except (subprocess.SubprocessError, OSError, json.JSONDecodeError):
            # 상태 확인이 안 되는 버전이면 일단 시도해 보게 한다
            res = {"available": True, "logged_in": True, "reason": None}
    res["model"] = MODEL
    _status_cache = (time.time(), res)
    return res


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
                                         "n_train", "n_test", "test", "cv") if result.get(k) is not None}
    if result.get("feature_importance"):
        keep["feature_importance_top15"] = result["feature_importance"][:15]
    if result.get("coefficients"):
        keep["coefficients"] = result["coefficients"][:40]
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
        "current_settings": current or {},
        "algorithms": _algorithms_brief(),
    }
    if experiment_id:
        exp = store.get_experiment(experiment_id)
        if exp and exp["dataset_id"] == dataset_id:
            ctx["shown_experiment"] = {
                "id": exp["id"], "algorithm_id": exp["algorithm_id"], "task": exp["task"], "target": exp["target"],
                "features": exp["features"], "group": exp["group_col"], "hyperparams": exp["hyperparams"],
                "test_size": exp["test_size"], "seed": exp["seed"], "cv_folds": exp.get("cv_folds") or 0, "status": exp["status"], "error": exp["error"],
                "result": _result_summary(exp["result"]),
            }
            if t := exp.get("tuning"):  # 자동 탐색 후 실행한 실험: 탐색 요약 (코드·전체 후보 목록은 빼고)
                ctx["shown_experiment"]["tuning"] = _round({
                    k: t.get(k) for k in ("scoring", "folds", "n_candidates", "current", "best", "best_params", "search")
                } | {"top_trials": t["trials"][:5]})
    hist = store.list_experiments(dataset_id)[:15]
    if hist:
        ctx["experiment_history"] = [_round({k: h.get(k) for k in ("id", "algorithm_id", "target", "task", "status",
                                                                    "metrics", "hyperparams")}) for h in hist]
    return ctx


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
    group_mode = algo.get("input_mode") == "group"
    raw_feats = a.get("features") if isinstance(a.get("features"), list) else []
    feats = [] if group_mode else [f for f in raw_feats if isinstance(f, str) and f in columns]
    payload = {"dataset_id": dataset_id, "algorithm_id": algo["id"], "target": a.get("target"),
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
                algo_task = "test" if algo.get("input_mode") == "group" else task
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
def _friendly_error(text: str) -> str:
    low = text.lower()
    if "authenticate" in low or "login" in low or "/login" in low:
        return ("Claude Code 로그인이 필요합니다. 터미널(PowerShell)에서 `claude`를 실행한 뒤 `/login`으로 "
                "로그인하고 다시 시도하세요.")
    if "usage limit" in low or "rate limit" in low or "limit reached" in low:
        return "Claude 구독 사용 한도에 도달했습니다. 잠시 후 다시 시도하세요."
    return text.strip()[-500:] or "Claude Code 호출에 실패했습니다."


def _command(session_id: str | None) -> list[str]:
    cmd = claude_cmd()
    if not cmd:
        raise SpecError("Claude Code(claude)를 찾을 수 없습니다. 설치 후 로그인하세요: https://claude.com/claude-code")
    args = cmd + ["-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
                  "--model", MODEL, "--system-prompt", SYSTEM_PROMPT,
                  "--tools", "WebSearch,WebFetch", "--allowedTools", "WebSearch", "WebFetch",
                  "--strict-mcp-config", "--setting-sources", "local"]
    if session_id:
        if not re.fullmatch(r"[0-9a-fA-F-]{8,64}", session_id):
            raise SpecError("잘못된 대화 세션입니다.")
        args += ["--resume", session_id]
    return args


def _tool_label(name: str, inp: dict) -> str:
    if name == "WebSearch":
        return f"웹 검색: {inp.get('query', '')}"
    if name == "WebFetch":
        return f"페이지 읽기: {inp.get('url', '')}"
    return name


def stream_chat(message: str, dataset_id: str, current: dict | None, experiment_id: int | None,
                session_id: str | None, stop: threading.Event):
    """NDJSON 이벤트(dict)를 차례로 내보낸다: delta / tool / done / error."""
    ctx = build_context(dataset_id, current, experiment_id)
    columns = [c["name"] for c in ctx["columns"]]
    args = _command(session_id)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(args, cwd=WORK_DIR, env=_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                            creationflags=_FLAGS)
    lines: queue.Queue = queue.Queue()

    def pump():
        for ln in proc.stdout:
            lines.put(ln)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    try:
        proc.stdin.write(build_prompt(message, ctx))
        proc.stdin.close()
    except OSError:
        pass

    deadline = time.time() + TIMEOUT_SEC
    text_parts: list[str] = []
    tools: list[str] = []
    new_session = session_id
    final = None
    saved = False

    def save(answer: str, actions: list | None = None, error: bool = False):
        nonlocal saved
        if saved:
            return None
        saved = True
        store.insert_chat(dataset_id, new_session, "user", message)
        return store.insert_chat(dataset_id, new_session, "assistant", answer, tools, actions, error)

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
            t = ev.get("type")
            if ev.get("session_id"):
                new_session = ev["session_id"]
            if t == "stream_event":
                e = ev.get("event") or {}
                if e.get("type") == "content_block_delta" and (e.get("delta") or {}).get("type") == "text_delta":
                    chunk = e["delta"].get("text", "")
                    text_parts.append(chunk)
                    yield {"type": "delta", "text": chunk}
                elif e.get("type") == "message_start" and text_parts:
                    # 도구 사용 뒤 새 메시지가 시작되면 문단을 나눈다
                    text_parts.append("\n\n")
                    yield {"type": "delta", "text": "\n\n"}
            elif t == "assistant":
                for block in (ev.get("message") or {}).get("content") or []:
                    if block.get("type") == "tool_use":
                        label = _tool_label(block.get("name", ""), block.get("input") or {})
                        tools.append(label)
                        yield {"type": "tool", "name": block.get("name"), "label": label}
            elif t == "result":
                final = ev
        proc.wait(timeout=10)
        if final is None or final.get("is_error"):
            err = _friendly_error(str((final or {}).get("result") or proc.stderr.read()))
            save(err, error=True)
            yield {"type": "error", "message": err, "session_id": new_session}
            return
        # result에는 마지막 메시지만 담기므로, 도구 사용 전 문단까지 포함한 스트림 텍스트를 우선 쓴다
        full = "".join(text_parts).strip() or final.get("result") or ""
        clean, raw_actions = split_actions(full)
        actions = validate_actions(raw_actions, current, columns, dataset_id)
        msg_id = save(clean, actions)
        yield {"type": "done", "session_id": new_session, "text": clean, "actions": actions, "message_id": msg_id,
               "duration_ms": final.get("duration_ms")}
    finally:
        # [중지]로 연결이 끊기면 제너레이터가 닫히며 여기로 온다 → 받은 데까지 기록
        if not saved and stop.is_set():
            save_stopped()
        if proc.poll() is None:
            proc.kill()
