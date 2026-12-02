"""테스트용 가짜 Claude Code CLI: stream-json 형식을 흉내 낸다."""
import json
import os
import sys

if sys.argv[1:3] == ["auth", "status"]:
    print(json.dumps({"loggedIn": True, "authMethod": "claude.ai"}))
    sys.exit(0)

prompt = sys.stdin.read()
with open(os.environ["FAKE_CLAUDE_LOG"], "w", encoding="utf-8") as f:
    json.dump({"argv": sys.argv[1:], "prompt": prompt}, f, ensure_ascii=False)


def out(ev):
    print(json.dumps(ev, ensure_ascii=False), flush=True)


SID = "11111111-2222-3333-4444-555555555555"
out({"type": "system", "subtype": "init", "session_id": SID})
if os.environ.get("FAKE_CLAUDE_MODE") == "auth_error":
    out({"type": "result", "subtype": "success", "is_error": True, "session_id": SID,
         "result": "Failed to authenticate: this login reached its time limit"})
    sys.exit(1)

answer = ("과적합 신호가 보입니다. **max_depth**를 낮춰 보세요.\n\n"
          "```hermes-actions\n"
          '[{"type": "set_hyperparams", "hyperparams": {"max_depth": 4}, "reason": "과적합 완화"},'
          ' {"type": "set_hyperparams", "hyperparams": {"max_depth": 999}, "reason": "범위 밖"},'
          ' {"type": "set_algorithm", "algorithm_id": "xgboost", "hyperparams": {"learning_rate": 0.05}, "reason": "부스팅"},'
          ' {"type": "set_algorithm", "algorithm_id": "ols", "reason": "분류에는 불가"},'
          ' {"type": "set_features", "features": ["sex", "pclass", "없는열"], "reason": "없는 열"},'
          ' {"type": "set_features", "features": ["sex", "pclass", "age"], "reason": "핵심 피처"}]\n'
          "```")
out({"type": "stream_event", "event": {"type": "message_start"}})
out({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "WebSearch",
                                                    "input": {"query": "titanic random forest"}}]}})
for i in range(0, len(answer), 20):
    out({"type": "stream_event", "event": {"type": "content_block_delta",
                                           "delta": {"type": "text_delta", "text": answer[i:i + 20]}}})
out({"type": "result", "subtype": "success", "is_error": False, "session_id": SID, "result": answer,
     "duration_ms": 1234})
