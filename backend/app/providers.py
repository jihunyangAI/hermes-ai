"""헤르메스 대화에 쓰는 AI 제공자: PC에 설치·로그인된 CLI를 호출한다 (API 키 없음).

- claude: Claude Code (`claude -p`, stream-json)
- codex:  OpenAI Codex CLI (`codex exec --json`, ChatGPT 로그인)
- gemini: Google Gemini CLI (`gemini --output-format stream-json`, Google 로그인)

공통 원칙: 파일·명령 도구는 쓰지 않고(읽기 전용·빈 작업 폴더) 웹 검색만 허용한다.
각 제공자의 Parser는 CLI 출력 한 줄(JSON)을 헤르메스 이벤트로 바꾼다:
  ("session", id) · ("delta", 텍스트) · ("tool", 표시 문구) · ("final", {"ok", "text", "error"})
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
_SESSION_RE = re.compile(r"[0-9a-zA-Z][0-9a-zA-Z-]{7,63}")  # 첫 글자가 '-'면 CLI 옵션으로 해석되므로 금지


_SHIM_JS = re.compile(r'"%dp0%\\([^"]+\.js)"', re.IGNORECASE)


def _unshim(path: str) -> list[str]:
    """npm이 만든 .cmd 실행 파일은 cmd.exe를 거치며 여러 줄 인자·따옴표가 깨진다 → node로 JS를 직접 실행."""
    p = Path(path)
    if p.suffix.lower() != ".cmd":
        return [path]
    try:
        m = _SHIM_JS.search(p.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return [path]
    node = p.parent / "node.exe"
    node_cmd = str(node) if node.exists() else shutil.which("node")
    js = p.parent / m.group(1) if m else None
    return [node_cmd, str(js)] if node_cmd and js and js.exists() else [path]


def _which(*names: str, extra: tuple[Path, ...] = ()) -> list[str] | None:
    for n in names:
        if p := shutil.which(n):
            return _unshim(p)
    for cand in extra:
        if cand.exists():
            return [str(cand)]
    return None


def _run(cmd: list[str], env: dict, timeout: int = 20) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
                          timeout=timeout, env=env, creationflags=_FLAGS, stdin=subprocess.DEVNULL)


def _check_session(session_id: str) -> None:
    if not isinstance(session_id, str) or not _SESSION_RE.fullmatch(session_id):
        from .registry import SpecError
        raise SpecError("잘못된 대화 세션입니다.")


class Provider:
    id = ""
    name = ""            # 화면 표시 이름
    vendor = ""          # 회사
    product = ""         # CLI 제품 이름
    install_url = ""
    install_hint = ""
    login_hint = ""
    default_model = ""
    streams = True       # 글자 단위 스트리밍 여부

    def env(self) -> dict:
        return {**os.environ, "PYTHONIOENCODING": "utf-8"}

    def cmd(self) -> list[str] | None:
        raise NotImplementedError

    def models(self) -> list[dict]:
        raise NotImplementedError

    def logged_in(self, cmd: list[str]) -> bool | None:
        """True/False, 확인할 수 없으면 None(일단 시도)."""
        return None

    def status(self) -> dict:
        cmd = self.cmd()
        if not cmd:
            st = {"available": False, "logged_in": False, "reason": "not_installed"}
        else:
            try:
                logged = self.logged_in(cmd)
            except (subprocess.SubprocessError, OSError):
                logged = None
            st = {"available": True, "logged_in": logged is not False, "reason": None if logged is not False else "not_logged_in"}
        return {"id": self.id, "name": self.name, "vendor": self.vendor, "product": self.product,
                "install_url": self.install_url, "install_hint": self.install_hint, "login_hint": self.login_hint,
                "default_model": self.default_model, "models": self.models(), "streams": self.streams, **st}

    def command(self, model: str, session_id: str | None, system_prompt: str, workdir: Path) -> tuple[list[str], dict]:
        raise NotImplementedError

    def parser(self) -> "Parser":
        raise NotImplementedError

    def stdin(self, prompt: str, system_prompt: str, session_id: str | None) -> str:
        """CLI 표준 입력으로 보낼 내용."""
        return prompt

    def friendly_error(self, text: str) -> str:
        low = text.lower()
        if any(k in low for k in ("authenticate", "login", "log in", "credential", "unauthorized")):
            return f"{self.product} 로그인이 필요합니다. {self.login_hint}"
        if any(k in low for k in ("usage limit", "rate limit", "limit reached", "quota", "resource_exhausted", "429")):
            return f"{self.name} 사용 한도에 도달했습니다. 잠시 후 다시 시도하거나 다른 모델을 고르세요."
        return text.strip()[-500:] or f"{self.product} 호출에 실패했습니다."


class Parser:
    def feed(self, ev: dict) -> list[tuple]:
        raise NotImplementedError


def _tool_label(kind: str, detail: str) -> str:
    return f"{kind}: {detail}" if detail else kind


# ---------------------------------------------------------------- Claude Code
class Claude(Provider):
    id, name, vendor, product = "claude", "Claude", "Anthropic", "Claude Code"
    install_url = "https://claude.com/claude-code"
    install_hint = "Claude Code를 설치하세요: https://claude.com/claude-code"
    login_hint = "PowerShell에서 `claude`를 실행하고 `/login`으로 로그인한 뒤 다시 확인하세요."
    default_model = os.environ.get("HERMES_CLAUDE_MODEL", "sonnet")

    def env(self) -> dict:
        # 헤르메스용 호출에는 사용자의 OMC 훅·플러그인이 끼어들지 않게 한다
        return {**super().env(), "DISABLE_OMC": "1"}

    def cmd(self):
        if p := os.environ.get("HERMES_CLAUDE_BIN"):
            return _unshim(p)
        return _which("claude", extra=(Path.home() / ".local" / "bin" / "claude.exe", Path.home() / ".local" / "bin" / "claude"))

    def models(self):
        return [{"id": "sonnet", "label": "Claude Sonnet", "note": "균형 (기본)"},
                {"id": "opus", "label": "Claude Opus", "note": "가장 깊이 있는 분석"},
                {"id": "haiku", "label": "Claude Haiku", "note": "가장 빠름"}]

    def logged_in(self, cmd):
        out = _run(cmd + ["auth", "status"], self.env())
        try:
            return bool(json.loads(out.stdout or "{}").get("loggedIn"))
        except json.JSONDecodeError:
            return None

    def command(self, model, session_id, system_prompt, workdir):
        args = self.cmd() + ["-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
                             "--model", model, "--system-prompt", system_prompt,
                             "--tools", "WebSearch,WebFetch", "--allowedTools", "WebSearch", "WebFetch",
                             "--strict-mcp-config", "--setting-sources", "local"]
        if session_id:
            _check_session(session_id)
            args += ["--resume", session_id]
        return args, self.env()

    def parser(self):
        return ClaudeParser()


class ClaudeParser(Parser):
    def __init__(self):
        self.text = False

    def feed(self, ev):
        out = []
        if ev.get("session_id"):
            out.append(("session", ev["session_id"]))
        t = ev.get("type")
        if t == "stream_event":
            e = ev.get("event") or {}
            if e.get("type") == "content_block_delta" and (e.get("delta") or {}).get("type") == "text_delta":
                out.append(("delta", e["delta"].get("text", "")))
                self.text = True
            elif e.get("type") == "message_start" and self.text:
                out.append(("delta", "\n\n"))  # 도구 사용 뒤 새 메시지가 시작되면 문단을 나눈다
        elif t == "assistant":
            for block in (ev.get("message") or {}).get("content") or []:
                if block.get("type") == "tool_use":
                    inp = block.get("input") or {}
                    name = block.get("name", "")
                    label = (_tool_label("웹 검색", inp.get("query", "")) if name == "WebSearch"
                             else _tool_label("페이지 읽기", inp.get("url", "")) if name == "WebFetch" else name)
                    out.append(("tool", label))
        elif t == "result":
            out.append(("final", {"ok": not ev.get("is_error"), "text": ev.get("result") or "",
                                  "error": str(ev.get("result") or "") if ev.get("is_error") else None}))
        return out


# ---------------------------------------------------------------- OpenAI Codex CLI (ChatGPT)
class Codex(Provider):
    id, name, vendor, product = "codex", "ChatGPT", "OpenAI", "Codex CLI"
    install_url = "https://developers.openai.com/codex/cli"
    install_hint = "Codex CLI를 설치하세요: PowerShell에서 `npm install -g @openai/codex`"
    login_hint = "PowerShell에서 `codex login`으로 ChatGPT 계정에 로그인한 뒤 다시 확인하세요."
    default_model = ""  # Codex 기본 모델
    streams = False     # 답변이 문단 단위로 한 번에 온다

    def cmd(self):
        if p := os.environ.get("HERMES_CODEX_BIN"):
            return _unshim(p)
        return _which("codex")

    def models(self):
        # Codex CLI가 받아 둔 모델 목록(표시용 이름만) — 없으면 기본 모델만
        out = [{"id": "", "label": "기본 모델", "note": "Codex가 정한 기본값"}]
        try:
            data = json.loads((Path.home() / ".codex" / "models_cache.json").read_text(encoding="utf-8"))
            for m in data.get("models", data if isinstance(data, list) else []):
                if isinstance(m, dict) and m.get("slug") and m.get("visibility") == "list":
                    out.append({"id": m["slug"], "label": m.get("display_name") or m["slug"], "note": ""})
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
        return out

    def logged_in(self, cmd):
        out = _run(cmd + ["login", "status"], self.env())
        txt = (out.stdout + out.stderr).lower()
        if "logged in" in txt and "not logged in" not in txt:
            return True
        return False if out.returncode != 0 or "not logged in" in txt else None

    def command(self, model, session_id, system_prompt, workdir):
        base = self.cmd() + ["exec"]
        if session_id:
            _check_session(session_id)
            base += ["resume", session_id]
        args = base + ["--json", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
                       "-c", 'sandbox_mode="read-only"', "-c", 'approval_policy="never"', "-c", 'web_search="live"',
                       "-c", f"developer_instructions={json.dumps(system_prompt, ensure_ascii=False)}"]
        for feature in CODEX_OFF:
            args += ["--disable", feature]
        if model:
            args += ["-m", model]
        return args + ["-"], self.env()  # 프롬프트는 표준 입력으로

    def parser(self):
        return CodexParser()


# 파일을 읽거나 명령을 실행할 수 있는 기능은 모두 끈다 (원본 데이터가 AI로 넘어가지 않도록). 웹 검색만 남는다.
CODEX_OFF = ("shell_tool", "unified_exec", "shell_snapshot", "apps", "plugins", "browser_use", "browser_use_external",
             "computer_use", "in_app_browser", "image_generation", "view_image", "multi_agent", "goals", "hooks",
             "skill_search")


class CodexParser(Parser):
    def __init__(self):
        self.n_msgs = 0
        self.err = None

    def feed(self, ev):
        out = []
        t = ev.get("type")
        if t == "thread.started" and ev.get("thread_id"):
            out.append(("session", ev["thread_id"]))
        elif t == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "agent_message" and item.get("text"):
                out.append(("delta", ("\n\n" if self.n_msgs else "") + item["text"]))
                self.n_msgs += 1
            elif item.get("type") == "web_search":
                q = (item.get("action") or {}).get("query") or item.get("query") or ""
                out.append(("tool", _tool_label("웹 검색", q)))
            elif item.get("type") in ("command_execution", "file_change", "mcp_tool_call", "collab_tool_call"):
                # 꺼 두었지만 혹시 실행되면 화면에 드러나게
                detail = item.get("command") or item.get("tool") or ""
                out.append(("tool", _tool_label(f"도구 사용({item['type']})", str(detail)[:120])))
        elif t in ("error", "turn.failed"):
            self.err = str((ev.get("error") or {}).get("message") if isinstance(ev.get("error"), dict) else ev.get("message") or ev)
            if t == "turn.failed":
                out.append(("final", {"ok": False, "text": "", "error": self.err}))
        elif t == "turn.completed":
            out.append(("final", {"ok": True, "text": "", "error": None}))
        return out


# ---------------------------------------------------------------- Google Gemini CLI
class Gemini(Provider):
    """Google Antigravity CLI(agy). 개인 Google 계정의 Gemini CLI 로그인은 Google이 막아 Antigravity로 옮겨 갔다."""
    id, name, vendor, product = "gemini", "Gemini", "Google", "Antigravity CLI"
    install_url = "https://antigravity.google"
    install_hint = "Antigravity CLI를 설치하세요: PowerShell에서 `winget install Google.AntigravityCLI`"
    login_hint = "PowerShell에서 `agy`를 한 번 실행해 Google 계정으로 로그인한 뒤 다시 확인하세요."
    default_model = ""
    _FALLBACK = [{"id": "gemini-4-hydrogen-medium", "label": "Gemini 4 Hydrogen (Medium)", "note": ""}]
    # 파일 읽기·쓰기, 명령 실행, MCP(브라우저 등)는 모두 거부 → 웹 검색만 남는다. 작업 폴더 밖 접근도 금지
    # (agy 권한은 도구 이름이 아니라 자원 종류로 건다: command/read_file/write_file/read_url/mcp/execute_url/download_url/unsandboxed)
    SETTINGS = {"allowNonWorkspaceAccess": False,
                "permissions": {"allow": [], "deny": [
                    "read_file(*)", "write_file(*)", "command(*)", "mcp(*)", "unsandboxed(*)",
                    "execute_url(*)", "download_url(*)",          # 내장 브라우저·다운로드
                    "read_url(127.0.0.1)", "read_url(localhost)",  # 헤르메스 엔진 등 이 PC의 서버
                ]}}

    def __init__(self):
        self._models: tuple[float, list[dict] | None] = (0.0, None)
        self._models_err = ""

    def cmd(self):
        if p := os.environ.get("HERMES_GEMINI_BIN"):
            return _unshim(p)
        local = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        extra = tuple(local.glob("Google.AntigravityCLI_*/agy.exe")) if local.exists() else ()
        return _which("agy", extra=extra)

    def _fetch_models(self) -> tuple[list[dict] | None, str]:
        """`agy models` → ([{id,label}] 또는 None, 실패 시 출력). 성공 10분·실패 1분 캐시, 실패해도 이전 목록은 유지."""
        at, cached = self._models
        if time.time() - at < (600 if cached is not None else 60) and at:
            return cached, self._models_err
        cmd = self.cmd()
        if not cmd:
            return None, ""
        try:
            r = _run(cmd + ["models"], self.env(), timeout=20)
            out = []
            for ln in (r.stdout or "").splitlines():
                parts = ln.strip().split("\t")
                if len(parts) == 2 and re.fullmatch(r"[\w.\-]+", parts[0]):
                    out.append({"id": parts[0], "label": parts[1], "note": ""})
            res = out if (r.returncode == 0 and out) else None
            err = "" if res else (r.stderr or r.stdout or "")
        except (subprocess.SubprocessError, OSError) as e:
            res, err = None, str(e)
        self._models = (time.time(), res or cached)
        self._models_err = err
        return res, err

    def models(self):
        base = [{"id": "", "label": "기본 모델", "note": "Antigravity 설정을 따름"}]
        if self._models[1] is None and not self._models[0]:
            self._fetch_models()  # 엔진을 막 켰을 때: 상태 확인 전에 모델을 고르는 경우
        return base + (self._models[1] or self._FALLBACK)

    def logged_in(self, cmd):
        res, err = self._fetch_models()
        if res is not None:
            return True
        low = err.lower()
        # 로그인 문제로 보일 때만 '로그인 필요', 그 밖의 실패(네트워크 등)는 일단 시도하게 둔다
        return False if any(k in low for k in ("auth", "login", "log in", "credential", "sign in")) else None

    def command(self, model, session_id, system_prompt, workdir):
        args = self.cmd() + ["-p", "", "--input-format", "stream-json", "--output-format", "stream-json",
                             "--disable-slash-commands", "--settings", json.dumps(self.SETTINGS)]
        if model:
            args += ["--model", model]
        if session_id:
            _check_session(session_id)
            args += ["--conversation", session_id]
        return args, self.env()

    def stdin(self, prompt, system_prompt, session_id):
        # agy에는 시스템 프롬프트 옵션이 없어 첫 질문 앞에 붙인다. 입력은 NDJSON 한 줄
        text = prompt if session_id else f"<헤르메스 지침>\n{system_prompt}\n</헤르메스 지침>\n\n{prompt}"
        return json.dumps({"event": "user", "message": {"content": text}}, ensure_ascii=False) + "\n"

    def parser(self):
        return GeminiParser()


class GeminiParser(Parser):
    """agy stream-json: init / step_update(agent_response text_delta, tool) / result."""

    def __init__(self):
        self.step = None
        self.any_text = False
        self.tools_seen: set = set()

    def feed(self, ev):
        out = []
        e = ev.get("event")
        if e == "init" and ev.get("conversation_id"):
            out.append(("session", ev["conversation_id"]))
        elif e == "step_update":
            su = ev.get("step_update") or {}
            if su.get("step_type") == "agent_response" and su.get("text_delta"):
                prefix = "\n\n" if self.any_text and su.get("step_index") != self.step else ""
                self.step = su.get("step_index")
                self.any_text = True
                out.append(("delta", prefix + su["text_delta"]))
            elif su.get("step_type") == "tool" and su.get("state") in ("DONE", "ERROR"):
                name = su.get("tool_name", "")
                params = (su.get("tool_info") or {}).get("parameters") or {}
                if su.get("step_index") in self.tools_seen:
                    return out
                self.tools_seen.add(su.get("step_index"))
                if name == "search_web":
                    label = _tool_label("웹 검색", str(params.get("query", "")))
                elif name == "read_url_content":
                    label = _tool_label("페이지 읽기", str(params.get("Url") or params.get("url") or "")[:120])
                else:
                    label = f"도구 사용({name})"
                out.append(("tool", label + (" — 차단됨" if su.get("state") == "ERROR" else "")))
        elif e == "result":
            r = ev.get("result") or {}
            ok = r.get("status") == "SUCCESS"
            err = r.get("error")
            err = err.get("message") if isinstance(err, dict) else err
            out.append(("final", {"ok": ok, "text": "" if self.any_text else (r.get("response") or ""),
                                  "error": None if ok else str(err or r)}))
        return out


PROVIDERS: dict[str, Provider] = {p.id: p for p in (Claude(), Codex(), Gemini())}


def get(provider_id: str) -> Provider:
    return PROVIDERS.get(provider_id) or PROVIDERS["claude"]


def label(provider_id: str, model: str) -> str:
    """'Claude Sonnet', 'ChatGPT · GPT-6-Luna' 같은 표시 이름."""
    p = get(provider_id)
    m = next((x for x in p.models() if x["id"] == model), None)
    if p.id == "claude" and m:
        return m["label"]
    return f"{p.name} · {m['label'] if m else (model or '기본 모델')}"
