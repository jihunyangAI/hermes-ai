"""선언형 알고리즘 레지스트리 (registry/*.yaml) 로더와 하이퍼파라미터 검증."""

import math
from functools import lru_cache
from typing import Any

import yaml

from .config import REGISTRY_DIR


class SpecError(ValueError):
    """사용자 설정이 잘못되었을 때 (HTTP 400으로 변환)."""


@lru_cache(maxsize=1)
def load_registry() -> dict[str, Any]:
    parts = yaml.safe_load((REGISTRY_DIR / "parts.yaml").read_text(encoding="utf-8"))
    algorithms: dict[str, dict] = {}
    for part in parts:
        part_algos = []
        for f in sorted((REGISTRY_DIR / part["id"]).glob("*.yaml")):
            algo = yaml.safe_load(f.read_text(encoding="utf-8"))
            algo.setdefault("input_mode", "features")
            algo.setdefault("binary_only", False)
            for hp in algo.get("hyperparameters", []):
                hp.setdefault("widget", {"bool": "toggle", "enum": "select"}.get(hp["type"], "number"))
            algorithms[algo["id"]] = algo
            part_algos.append(algo)
        part["algorithms"] = sorted(part_algos, key=lambda a: a.get("order", 99))
    return {"parts": parts, "algorithms": algorithms}


def get_algorithm(algo_id: str) -> dict:
    algo = load_registry()["algorithms"].get(algo_id)
    if not algo:
        raise SpecError(f"알 수 없는 알고리즘: {algo_id}")
    return algo


def resolve_hyperparams(algo: dict, task: str, given: dict | None) -> dict:
    """기본값을 채우고, 타입 변환과 범위 검사를 한다. 해당 task에 쓰이지 않는 파라미터는 제외."""
    given = given or {}
    out: dict[str, Any] = {}
    for hp in algo.get("hyperparameters", []):
        if "tasks" in hp and task not in hp["tasks"]:
            continue
        key, label = hp["key"], hp.get("label", hp["key"])
        raw = given.get(key, hp["default"])
        try:
            if hp["type"] == "int":
                val: Any = int(round(float(raw)))
            elif hp["type"] == "float":
                val = float(raw)
            elif hp["type"] == "bool":
                val = raw if isinstance(raw, bool) else str(raw).lower() in ("1", "true", "yes", "on")
            elif hp["type"] == "enum":
                val = str(raw)
                if val not in hp["options"]:
                    raise SpecError(f"'{label}' 값은 {hp['options']} 중 하나여야 합니다 (입력: {val})")
            else:
                val = raw
        except (TypeError, ValueError) as e:
            if isinstance(e, SpecError):
                raise
            raise SpecError(f"'{label}' 값이 올바르지 않습니다: {raw!r}") from None
        if hp["type"] in ("int", "float"):
            if not math.isfinite(val):
                raise SpecError(f"'{label}' 값은 유한한 숫자여야 합니다 (입력: {raw!r})")
            if "min" in hp and val < hp["min"]:
                raise SpecError(f"'{label}' 값은 {hp['min']} 이상이어야 합니다 (입력: {val})")
            if "max" in hp and val > hp["max"]:
                raise SpecError(f"'{label}' 값은 {hp['max']} 이하여야 합니다 (입력: {val})")
        out[key] = val
    return out
