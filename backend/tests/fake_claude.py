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
if os.environ.get("FAKE_CLAUDE_MODE") == "goal":
    answer = ("**목표 해석**: 생존 요인 해석 + 예측.\n\n"
              "```hermes-actions\n" + json.dumps([
                  {"type": "scenario", "title": "요인 해석", "algorithm_id": "logit", "target": "survived",
                   "features": ["pclass", "sex", "age"], "cv_folds": 5, "reason": "계수로 해석"},
                  {"type": "scenario", "title": "예측", "algorithm_id": "random_forest", "target": "survived",
                   "features": ["pclass", "sex", "age", "fare"], "hyperparams": {"n_estimators": 100}, "reason": "예측력"},
                  {"type": "scenario", "title": "요금 비교", "algorithm_id": "mannwhitney", "target": "fare", "group": "survived"},
                  {"type": "scenario", "title": "불가능: 범주 타겟 회귀", "algorithm_id": "ols", "target": "sex", "features": ["age"]},
                  {"type": "scenario", "title": "불가능: 3수준 그룹", "algorithm_id": "ttest", "target": "fare", "group": "pclass"},
                  {"type": "model_advice", "algorithm_id": "knn", "level": "not_recommended", "reason": "해석 불가"},
                  {"type": "model_advice", "algorithm_id": "logit", "level": "recommended", "reason": "오즈비"},
                  {"type": "model_advice", "algorithm_id": "없는모델", "level": "recommended", "reason": "x"},
              ], ensure_ascii=False) + "\n```")
out({"type": "stream_event", "event": {"type": "message_start"}})
out({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "WebSearch",
                                                    "input": {"query": "titanic random forest"}}]}})
for i in range(0, len(answer), 20):
    out({"type": "stream_event", "event": {"type": "content_block_delta",
                                           "delta": {"type": "text_delta", "text": answer[i:i + 20]}}})
out({"type": "result", "subtype": "success", "is_error": False, "session_id": SID, "result": answer,
     "duration_ms": 1234})
