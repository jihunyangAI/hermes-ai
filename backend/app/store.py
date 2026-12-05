"""로컬 SQLite 저장소 (데이터셋·실험 메타데이터)."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL,          -- upload | example
    file_name TEXT NOT NULL,       -- 생성 코드에서 읽는 파일 이름
    path TEXT NOT NULL,
    encoding TEXT NOT NULL,
    sep TEXT NOT NULL,
    n_rows INTEGER, n_cols INTEGER,
    example_id TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT NOT NULL REFERENCES datasets(id),
    algorithm_id TEXT NOT NULL,
    part TEXT NOT NULL,
    task TEXT NOT NULL,
    target TEXT NOT NULL,
    features TEXT NOT NULL,        -- JSON
    group_col TEXT,
    hyperparams TEXT NOT NULL,     -- JSON
    test_size REAL, seed INTEGER,
    status TEXT NOT NULL,          -- success | error
    error TEXT,
    result TEXT,                   -- JSON
    code_python TEXT, code_r TEXT,
    hermes TEXT,                   -- JSON (해설)
    log TEXT,
    runtime_sec REAL,
    created_at TEXT NOT NULL,
    r_run TEXT,                    -- JSON: R로 실행해 비교한 결과
    cv_folds INTEGER,              -- 교차검증 조각 수 (0/NULL = 안 함)
    tuning TEXT,                   -- JSON: 자동 탐색 결과 (탐색 후 실행한 실험만)
    deep INTEGER,                  -- 심화 진단을 켰는지 (1/0)
    impute TEXT                    -- 결측 대체: median · knn · iterative (+flag = 결측 표시 열)
);
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT NOT NULL,
    session_id TEXT,               -- Claude Code 세션 (대화 단위)
    role TEXT NOT NULL,            -- user | assistant
    text TEXT NOT NULL,
    tools TEXT,                    -- JSON: 사용한 웹 검색 등
    actions TEXT,                  -- JSON: 설정 변경안
    applied TEXT,                  -- JSON: 변경안별 적용 여부
    error INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    provider TEXT,                 -- 답한 AI (claude | codex | gemini)
    model TEXT
);
CREATE INDEX IF NOT EXISTS ix_chat_dataset ON chat_messages(dataset_id, id);
"""

JSON_COLS = {"features", "hyperparams", "result", "hermes", "tools", "actions", "applied", "r_run", "tuning"}


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db() -> None:
    with connect() as con:
        con.executescript(SCHEMA)
        cols = {r[1] for r in con.execute("PRAGMA table_info(experiments)")}
        for col, typ in (("r_run", "TEXT"), ("cv_folds", "INTEGER"), ("tuning", "TEXT"), ("deep", "INTEGER"), ("impute", "TEXT")):  # 이전 버전 DB
            if col not in cols:
                con.execute(f"ALTER TABLE experiments ADD COLUMN {col} {typ}")
        chat_cols = {r[1] for r in con.execute("PRAGMA table_info(chat_messages)")}
        for col in ("provider", "model"):
            if col not in chat_cols:
                con.execute(f"ALTER TABLE chat_messages ADD COLUMN {col} TEXT")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    for k in JSON_COLS & d.keys():
        if d[k] is not None:
            d[k] = json.loads(d[k])
    return d


def insert_dataset(**fields: Any) -> None:
    fields.setdefault("created_at", now())
    cols = ", ".join(fields)
    with connect() as con:
        con.execute(f"INSERT INTO datasets ({cols}) VALUES ({', '.join('?' * len(fields))})", tuple(fields.values()))


def set_dataset_path(dataset_id: str, path: str) -> None:
    with connect() as con:
        con.execute("UPDATE datasets SET path = ? WHERE id = ? AND path != ?", (path, dataset_id, path))


def get_dataset(dataset_id: str) -> dict | None:
    with connect() as con:
        return _row(con.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone())


def next_experiment_no() -> int:
    with connect() as con:
        r = con.execute("SELECT seq FROM sqlite_sequence WHERE name = 'experiments'").fetchone()
        return (r[0] if r else 0) + 1


def insert_experiment(**fields: Any) -> int:
    fields.setdefault("created_at", now())
    for k in JSON_COLS & fields.keys():
        if fields[k] is not None:
            fields[k] = json.dumps(fields[k], ensure_ascii=False)
    cols = ", ".join(fields)
    with connect() as con:
        cur = con.execute(
            f"INSERT INTO experiments ({cols}) VALUES ({', '.join('?' * len(fields))})", tuple(fields.values())
        )
        return int(cur.lastrowid)


def get_experiment(exp_id: int) -> dict | None:
    with connect() as con:
        return _row(con.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone())


def set_r_run(exp_id: int, r_run: dict) -> None:
    with connect() as con:
        con.execute("UPDATE experiments SET r_run = ? WHERE id = ?", (json.dumps(r_run, ensure_ascii=False), exp_id))


def set_tuning(exp_id: int, tuning: dict) -> None:
    with connect() as con:
        con.execute("UPDATE experiments SET tuning = ? WHERE id = ?", (json.dumps(tuning, ensure_ascii=False, default=float), exp_id))


def set_hermes(exp_id: int, hermes: dict) -> None:
    with connect() as con:
        con.execute("UPDATE experiments SET hermes = ? WHERE id = ?", (json.dumps(hermes, ensure_ascii=False), exp_id))


def list_experiments(dataset_id: str | None = None) -> list[dict]:
    q = ("SELECT id, dataset_id, algorithm_id, part, task, target, status, result, hyperparams, runtime_sec, created_at, (tuning IS NOT NULL AND tuning != 'null') AS tuned "
         "FROM experiments")
    args: tuple = ()
    if dataset_id:
        q += " WHERE dataset_id = ?"
        args = (dataset_id,)
    with connect() as con:
        rows = [_row(r) for r in con.execute(q + " ORDER BY id DESC LIMIT 200", args).fetchall()]
    for r in rows:  # 목록에는 지표만
        res = r.pop("result") or {}
        r["metrics"] = res.get("metrics")
    return rows


# ---------------------------------------------------------------- 헤르메스 대화 기록
def insert_chat(dataset_id: str, session_id: str | None, role: str, text: str, tools: list | None = None,
                actions: list | None = None, error: bool = False, provider: str | None = None,
                model: str | None = None) -> int:
    with connect() as con:
        cur = con.execute(
            "INSERT INTO chat_messages (dataset_id, session_id, role, text, tools, actions, applied, error, created_at, "
            "provider, model) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (dataset_id, session_id, role, text, json.dumps(tools or [], ensure_ascii=False),
             json.dumps(actions or [], ensure_ascii=False), json.dumps([False] * len(actions or [])), int(error), now(),
             provider, model),
        )
        return int(cur.lastrowid)


def chat_session_provider(session_id: str) -> str | None:
    """대화 세션을 만든 AI 제공자. 이전 버전 기록(제공자 미기록)은 Claude."""
    with connect() as con:
        r = con.execute("SELECT provider FROM chat_messages WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                        (session_id,)).fetchone()
    return None if r is None else (r[0] or "claude")


def latest_chat(dataset_id: str) -> dict:
    """데이터셋의 가장 최근 대화(세션) 메시지들."""
    with connect() as con:
        r = con.execute("SELECT session_id FROM chat_messages WHERE dataset_id = ? AND session_id IS NOT NULL "
                        "ORDER BY id DESC LIMIT 1", (dataset_id,)).fetchone()
        if not r:
            return {"session_id": None, "messages": []}
        rows = con.execute("SELECT * FROM chat_messages WHERE dataset_id = ? AND session_id = ? ORDER BY id",
                           (dataset_id, r[0])).fetchall()
    msgs = [_row(x) for x in rows]
    for m in msgs:
        m["error"] = bool(m["error"])
    return {"session_id": r[0], "messages": msgs}


def set_chat_applied(message_id: int, index: int) -> None:
    with connect() as con:
        r = con.execute("SELECT applied FROM chat_messages WHERE id = ?", (message_id,)).fetchone()
        if not r:
            return
        applied = json.loads(r[0] or "[]")
        if 0 <= index < len(applied):
            applied[index] = True
            con.execute("UPDATE chat_messages SET applied = ? WHERE id = ?", (json.dumps(applied), message_id))
