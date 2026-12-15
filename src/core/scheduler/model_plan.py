"""将模型提交的计划编译为依赖图，逐个调用已注册的工具并汇总结果。"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import Any

from jsonschema import Draft202012Validator

from core.registry import ToolRegistry
from core.tools import ToolResult
from core.tools.core import DEFAULT_TOOL_MAX_BYTES, _is_cancelled

from .executor import execute
from .resources import Access

PLAN = "execute_plan"
_ID = r"[A-Za-z_][A-Za-z0-9_-]{0,63}"
_REF = re.compile(rf"({_ID})\.data(?:\.[^.]+)*")
_PARAMETERS = {
    "type": "object", "required": ["tasks"], "additionalProperties": False,
    "properties": {"tasks": {
        "type": "array", "minItems": 1, "maxItems": 32,
        "items": {
            "type": "object", "required": ["id", "tool", "args"],
            "additionalProperties": False,
            "properties": {
                "id": {"type": "string", "pattern": f"^{_ID}$"},
                "tool": {"type": "string", "minLength": 1},
                "args": {"type": "object"},
                "depends_on": {"type": "array", "items": {"type": "string"},
                               "uniqueItems": True},
            },
        },
    }},
}
_VALIDATOR = Draft202012Validator(_PARAMETERS)


def model_schemas(registry: ToolRegistry) -> list[dict[str, Any]]:
    schemas = registry.get_schemas()
    if schemas and registry.get(PLAN) is None:
        schemas.append({"type": "function", "function": {
            "name": PLAN,
            "description": (
                "Call alone to run a DAG of up to 32 registered tool calls. "
                "Each task has a unique id, tool, args and optional depends_on IDs. "
                'Use {"$ref":"A.data"} or {"$ref":"A.data.items.0.path"} as an entire '
                "argument value to reuse typed output. References imply success dependencies. "
                "Independent tasks may run concurrently. Do not nest plans. "
                "Use another model turn if interpreting output requires reasoning."
            ),
            "parameters": deepcopy(_PARAMETERS),
        }})
    return schemas


def _walk(value: Any, reference: Callable[[str], Any]) -> Any:
    if isinstance(value, list):
        return [_walk(v, reference) for v in value]
    if isinstance(value, dict):
        if "$ref" in value:
            ref = value["$ref"]
            if len(value) != 1 or not isinstance(ref, str) or not _REF.fullmatch(ref):
                raise ValueError("Expected a standalone $ref of the form A.data.field")
            return reference(ref)
        return {k: _walk(v, reference) for k, v in value.items()}
    return value


def _compile(
    args: dict[str, Any], registry: ToolRegistry
) -> tuple[dict[str, int], list[Access], dict[int, set[int]]]:
    error = next(_VALIDATOR.iter_errors(args), None)
    if error:
        raise ValueError(f"{error.json_path}: {error.message}")
    tasks = args["tasks"]
    deps: dict[str, set[str]] = {}
    dynamic: set[str] = set()
    for task in tasks:
        name, key = task["tool"], task["id"]
        if key in deps:
            raise ValueError(f"Duplicate task id: {key}")
        if name == PLAN or registry.get(name) is None:
            raise ValueError(f"Unknown or nested tool: {name}")
        if "$ref" in task["args"]:
            raise ValueError("Place references inside args")
        refs: set[str] = set()
        _walk(task["args"], lambda ref: refs.add(ref.split(".")[0]))
        if refs:
            dynamic.add(key)
        deps[key] = refs.union(task.get("depends_on", []))

    # 先按显式依赖做稳定的拓扑排序，再添加资源约束，允许引用写在后面的任务。
    ordered: dict[str, int] = {}
    accesses: list[Access] = []
    required: dict[int, set[int]] = {}
    while len(ordered) < len(tasks):
        for task in tasks:
            key = task["id"]
            if key in ordered or not deps[key] <= ordered.keys():
                continue
            i = len(ordered)
            ordered[key] = i
            required[i] = {ordered[parent] for parent in deps[key]}
            target = registry.get(task["tool"])
            assert target is not None
            # 引用解析前无法确定目标文件，先按整个工作区判断冲突。
            accesses.append(
                Access(target.is_parallel_safe) if key in dynamic
                else registry._access(target, task["args"])
            )
            break
        else:
            unknown = set().union(*deps.values()) - deps.keys()
            if unknown:
                raise ValueError(f"Unknown dependencies: {sorted(unknown)}")
            raise ValueError("Cyclic plan dependencies")
    return ordered, accesses, required


def _json(value: Any) -> str:
    # 转义 Unicode 换行符，避免按行截断工具输出时破坏 JSON。
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return text.replace("\x85", "\\u0085").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _resolve(args: dict[str, Any], completed: dict[str, ToolResult]) -> dict[str, Any]:
    remaining = 1024 * 1024

    def lookup(ref: str) -> Any:
        nonlocal remaining
        key, _, *path = ref.split(".")
        value = completed[key].data
        for part in path:
            if isinstance(value, dict) and part in value:
                value = value[part]
            elif isinstance(value, list) and part.isascii() and part.isdecimal() and int(part) < len(value):
                value = value[int(part)]
            else:
                raise ValueError(f"Unresolved reference: {ref}")
        # 按展开后的字节数累计开销，反序列化为每个引用方生成独立副本。
        encoded = _json(value)
        remaining -= len(encoded.encode())
        if remaining < 0:
            raise ValueError("Referenced arguments exceed 1 MiB")
        return json.loads(encoded)

    return _walk(args, lookup)


async def execute_plan(
    args: dict[str, Any], registry: ToolRegistry, signal: Any,
    dispatch: Callable[[str, str, dict[str, Any]], Awaitable[ToolResult]],
) -> ToolResult:
    try:
        ordered, accesses, required = _compile(args, registry)
    except (TypeError, ValueError, RecursionError) as exc:
        return ToolResult(ok=False, error=f"Invalid plan: {exc}")

    tasks = {t["id"]: t for t in args["tasks"]}
    ids = list(ordered)
    completed: dict[str, ToolResult] = {}
    cancelled: set[str] = set()
    terminated = False

    async def run(i: int) -> ToolResult:
        nonlocal terminated
        key = ids[i]
        task = tasks[key]
        if terminated or _is_cancelled(signal):
            cancelled.add(key)
            return ToolResult(ok=False, error="Plan stopped")
        try:
            resolved = _resolve(task["args"], completed)
            result = await dispatch(key, task["tool"], resolved)
        except Exception as exc:
            result = ToolResult(ok=False, error=str(exc))
        if not result.ok and _is_cancelled(signal):
            cancelled.add(key)
        completed[key] = result
        terminated |= result.terminate
        return result

    results = await execute(accesses, run, registry.max_concurrency, required)
    report: dict[str, dict[str, Any]] = {}
    for key in tasks:
        i = ordered[key]
        result = results[i]
        failed = [ids[j] for j in sorted(required[i]) if not results[j].ok]
        if failed:
            report[key] = {"status": "skipped", "failed_dependencies": failed}
        elif not result.ok:
            report[key] = {
                "status": "cancelled" if key in cancelled else "failed",
                "error": (result.error or "Unknown error")[:512],
            }
        else:
            try:
                _json(result.data)
                data = result.data
            except (TypeError, ValueError, RecursionError):
                data = str(result.serialize())
            report[key] = {"status": "success", "data": data}

    # 超限时缩减各项内容，保留完整的 JSON 结构和每个节点的状态。
    text = _json(report)
    if len(text.encode()) > DEFAULT_TOOL_MAX_BYTES:
        for row in report.values():
            for field in ("data", "error", "failed_dependencies"):
                if field in row and len(_json(row[field]).encode()) > 1024:
                    row[field] = None
                    row["truncated"] = True
        text = _json(report)
    ok = all(r.ok for r in results)
    return ToolResult(ok=ok, data=text if ok else None, error=None if ok else text,
                      terminate=terminated)
