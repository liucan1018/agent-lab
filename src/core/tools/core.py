"""根据函数签名或显式参数模型声明工具，统一校验参数和处理执行结果。"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextvars import copy_context
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from threading import Event, Lock
from typing import Any, get_type_hints, overload

from jsonschema.exceptions import ValidationError as SchemaValidationError
from jsonschema.validators import validator_for
from pydantic import BaseModel, ConfigDict, RootModel, TypeAdapter, ValidationError, create_model
from referencing import Registry

from llm.models import ContentBlock

DEFAULT_TOOL_MAX_BYTES = 50 * 1024
DEFAULT_TOOL_MAX_LINES = 2000
_CONTENT_BLOCKS = TypeAdapter(list[ContentBlock])
_SCHEMA_REGISTRY = Registry()
_LINE_ENDINGS = ("\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")
_CANCEL_POLL_SECONDS = 0.05


def truncate_tool_output(
    content: str,
    max_bytes: int = DEFAULT_TOOL_MAX_BYTES,
    max_lines: int = DEFAULT_TOOL_MAX_LINES,
) -> str:
    """保留输出开头。正文和截断提示合计不超过指定的 UTF-8 字节数和行数。"""
    if not content or max_bytes <= 0 or max_lines <= 0:
        return ""

    encoded = content.encode("utf-8", errors="replace")
    total_bytes = len(encoded)
    lines = content.splitlines(keepends=True)
    total_lines = len(lines)
    if total_bytes <= max_bytes and total_lines <= max_lines:
        return encoded.decode("utf-8")

    def notice(shown_lines: int, shown_bytes: int) -> str:
        return (
            f"[Output truncated: showing {shown_lines} of {total_lines} lines "
            f"({shown_bytes / 1024:.1f}KB of {total_bytes / 1024:.1f}KB)]"
        )

    body_lines = min(total_lines, max_lines - 1)
    # 提示只包含 ASCII。用保留量的上界预留空间，最后填入实际计数。
    footer = notice(body_lines, min(total_bytes, max_bytes))
    detailed = len(footer) <= max_bytes
    if not detailed:
        footer = "[Output truncated]"
        if len(footer) > max_bytes:
            footer = "." * min(3, max_bytes)

    byte_budget = max(0, max_bytes - len(footer) - 1)
    body = encoded
    if body_lines < total_lines:
        body = "".join(lines[:body_lines]).encode("utf-8", errors="replace")
    prefix = body[:byte_budget].decode("utf-8", errors="ignore")
    kept = prefix.splitlines(keepends=True)
    if len(body) > byte_budget and len(kept) > 1 and not prefix.endswith(_LINE_ENDINGS):
        kept.pop()
        prefix = "".join(kept)
    if detailed:
        footer = notice(len(kept), len(prefix.encode("utf-8")))
    separator = "\n" if prefix and not prefix.endswith(_LINE_ENDINGS) else ""
    return prefix + separator + footer


@dataclass
class ToolResult:
    """保存工具输出或错误信息，以及调用方所需的执行状态。"""

    ok: bool
    data: Any = None
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    terminate: bool = False

    def serialize(self) -> Any:
        """生成写入历史的消息内容。多模态内容块原样保留，文本按字节数和行数截断。"""
        if not self.ok:
            raw = self.error or "Unknown error"
            return truncate_tool_output(str(raw))
        if isinstance(self.data, list) and self.data and all(
            isinstance(item, dict) and item.get("type") in ("image", "text")
            for item in self.data
        ):
            try:
                _CONTENT_BLOCKS.validate_python(self.data)
            except ValidationError:
                pass
            else:
                return self.data
        return truncate_tool_output(str(self.data))


_FRAMEWORK_RESERVED_PARAMS: frozenset[str] = frozenset(
    {"on_update", "signal", "tool_call_id"}
)


def _is_cancelled(signal: Any) -> bool:
    check = getattr(signal, "is_cancelled", None)
    return bool(check() if callable(check) else getattr(signal, "cancelled", False))


def _discard_worker_result(worker: asyncio.Future[Any]) -> None:
    """收取迟到的异常或协程，避免其在已中断的调用之后继续执行。"""
    if worker.cancelled() or worker.exception() is not None:
        return
    value = worker.result()
    if inspect.iscoroutine(value):
        value.close()
    elif isinstance(value, asyncio.Future):
        if not value.cancel() and not value.cancelled():
            value.exception()


class Tool:
    """将可调用对象、参数校验规则和执行限制封装为模型可调用的工具。"""

    func: Callable[..., Any]
    name: str
    description: str
    prompt_snippet: str
    prompt_guidelines: list[str]
    raw_schema: dict[str, Any] | None
    timeout: float | None
    is_parallel_safe: bool
    is_async: bool
    params_model: type[BaseModel] | None
    is_mcp: bool = False

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        prompt_snippet: str | None = None,
        prompt_guidelines: Sequence[str] | None = None,
        params_model: type[BaseModel] | None = None,
        raw_schema: dict[str, Any] | None = None,
        timeout: float | None = None,
        is_parallel_safe: bool = False,
        file_resource: Callable[[dict[str, Any]], Path | None] | None = None,
        delegates: bool = False,
        is_mcp: bool = False,
    ):
        self.func = func
        self.name = name or func.__name__
        # 未显式指定描述时，函数文档字符串会进入发送给模型的工具定义。
        self.description = description or (inspect.getdoc(func) or "")
        self.prompt_snippet = (
            prompt_snippet
            if prompt_snippet is not None
            else self._extract_summary(self.description)
        )
        self.prompt_guidelines = list(prompt_guidelines) if prompt_guidelines else []
        self.raw_schema = deepcopy(raw_schema)
        if self.raw_schema is not None:
            validator_for(self.raw_schema).check_schema(self.raw_schema)
        self.timeout = timeout
        self.is_parallel_safe = is_parallel_safe
        self.file_resource = file_resource
        self.delegates = delegates
        self.is_mcp = is_mcp
        self.is_async = inspect.iscoroutinefunction(func)
        sig = inspect.signature(func)
        self._positional_only = [
            param for param in sig.parameters.values()
            if param.kind is inspect.Parameter.POSITIONAL_ONLY
        ]
        self._accepts_on_update = "on_update" in sig.parameters
        self._accepts_signal = "signal" in sig.parameters
        self._accepts_tool_call_id = "tool_call_id" in sig.parameters
        self.params_model = params_model or (
            None if raw_schema is not None else self._create_params_model(func)
        )
        self._serial_guard = Lock()
        self._unfinished_readers: set[Future[None]] = set()
        self._serial_call: Future[None] | None = None
        self._unfinished_worker: Future[None] | None = None

    @staticmethod
    def _extract_summary(desc: str) -> str:
        """从工具描述中提取首句，作为系统提示中的简短说明。"""
        if not desc:
            return ""
        line = desc.strip().split("\n")[0].strip()
        if not line:
            return ""
        for sep in (". ", "。", "."):
            if sep in line:
                line = line.split(sep)[0].strip()
                break
        return line

    def _create_params_model(self, func: Callable[..., Any]) -> type[BaseModel]:
        """根据函数签名构建 Pydantic 参数模型。"""
        hints = get_type_hints(func, include_extras=True)
        fields: dict[str, Any] = {}
        for param_name, param in inspect.signature(func).parameters.items():
            if param_name in _FRAMEWORK_RESERVED_PARAMS:
                continue
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                raise TypeError(
                    f"tool '{func.__name__}': parameter '{param_name}' is "
                    "*args/**kwargs, which is not supported（不支持）"
                )
            if param_name not in hints:
                raise TypeError(
                    f"tool '{func.__name__}': parameter '{param_name}' has no type annotation（没有类型标注）"
                )
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[param_name] = (hints[param_name], default)

        try:
            model = create_model(
                f"{func.__name__}_Args",
                __config__=ConfigDict(extra="forbid"),
                **fields,
            )
            return model
        except Exception as exc:
            raise TypeError(
                f"tool '{func.__name__}': cannot build parameter schema: {exc}"
            ) from exc

    def to_openai_schema(self) -> dict[str, Any]:
        """生成符合 OpenAI 工具协议的定义。"""
        if self.raw_schema is not None:
            params = deepcopy(self.raw_schema)
        elif self.params_model is not None:
            params = self.params_model.model_json_schema()
        else:
            params = {}
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": params,
            },
        }

    def _prepare_call(
        self, args: dict[str, Any], injected: dict[str, Any]
    ) -> Callable[[], Any]:
        if self.raw_schema is not None:
            validator = validator_for(self.raw_schema)
            validator(self.raw_schema, registry=_SCHEMA_REGISTRY).validate(args)

        if self.params_model is None:
            positional: list[Any] = [args]
            kwargs = injected
        else:
            validated = self.params_model.model_validate(args)
            # 浅展开，保留嵌套模型、字段默认值和允许的额外参数。
            positional = []
            values = validated.root if isinstance(validated, RootModel) else validated
            kwargs = {**dict(values), **injected}

        for param in self._positional_only[len(positional):]:
            value = kwargs.pop(param.name, param.default)
            if value is inspect.Parameter.empty:
                raise TypeError(f"Missing positional-only argument '{param.name}'")
            positional.append(value)
        return partial(self.func, *positional, **kwargs)

    @property
    def has_unfinished_worker(self) -> bool:
        """调用已经中断，但串行工具的同步函数仍在运行。"""
        worker = self._unfinished_worker
        return worker is not None and not worker.done()

    @property
    def has_unfinished_reader(self) -> bool:
        with self._serial_guard:
            self._unfinished_readers = {f for f in self._unfinished_readers if not f.done()}
            return bool(self._unfinished_readers)

    async def _reserve_serial_call(self) -> Future[None]:
        # 工具实例可由不同事件循环复用，完成通知不能绑定在某个循环上。
        while True:
            with self._serial_guard:
                active = self._serial_call
                if active is None or active.done():
                    self._serial_call = Future()
                    return self._serial_call
            await asyncio.shield(asyncio.wrap_future(active))

    async def _invoke(
        self, call: Callable[[], Any], stopped: Event, worker_state: Future[None] | None,
        file_locked: bool,
    ) -> Any:
        serial_call = None if self.is_parallel_safe or file_locked else await self._reserve_serial_call()
        try:
            if worker_state is None:
                value = call()
            else:
                def run_sync() -> Any:
                    if not worker_state.set_running_or_notify_cancel():
                        return None
                    try:
                        if not stopped.is_set():
                            return call()
                    finally:
                        worker_state.set_result(None)

                loop = asyncio.get_running_loop()
                worker = loop.run_in_executor(None, copy_context().run, run_sync)
                try:
                    value = await asyncio.shield(worker)
                except asyncio.CancelledError:
                    stopped.set()
                    worker_state.cancel()  # 仍在线程池排队的调用可以直接撤销
                    worker.add_done_callback(_discard_worker_result)
                    if self.is_parallel_safe and worker_state.running():
                        with self._serial_guard:
                            self._unfinished_readers.add(worker_state)
                    if serial_call is not None and worker_state.running():
                        self._unfinished_worker = worker_state
                        # 工作线程实际退出时唤醒等待者，即使原事件循环已经关闭。
                        worker_state.add_done_callback(
                            lambda _, slot=serial_call: slot.set_result(None)
                        )
                        serial_call = None
                    raise
            return await value if inspect.isawaitable(value) else value
        finally:
            if serial_call is not None:
                serial_call.set_result(None)

    async def execute(
        self,
        args: dict[str, Any],
        signal: Any | None = None,
        on_update: Callable[[Any], None] | None = None,
        tool_call_id: str | None = None,
        *,
        file_locked: bool = False,
        on_detach: Callable[[Future[None]], None] | None = None,
    ) -> ToolResult:
        """运行工具并包装普通异常。调用方对 asyncio 任务本身的取消继续传播。

        超时或中断时，仍在执行的同步调用会设置 meta["worker_still_running"]。
        串行工具在该同步函数退出后才能再次执行。
        """
        stopped = Event()
        task: asyncio.Task[Any] | None = None

        def guarded_on_update(partial: Any) -> None:
            if not stopped.is_set() and on_update is not None:
                on_update(partial)

        try:
            if _is_cancelled(signal):
                return ToolResult(ok=False, error="Tool call interrupted by user")
            if self.has_unfinished_worker:
                return ToolResult(ok=False, error=f"Tool '{self.name}' is still running")

            injected: dict[str, Any] = {}
            if self._accepts_on_update:
                injected["on_update"] = guarded_on_update
            if self._accepts_signal:
                injected["signal"] = signal
            if self._accepts_tool_call_id:
                if tool_call_id is not None:
                    injected["tool_call_id"] = tool_call_id
                else:
                    param = inspect.signature(self.func).parameters.get("tool_call_id")
                    if param is not None and param.default is inspect.Parameter.empty:
                        injected["tool_call_id"] = ""
            try:
                call = self._prepare_call(args, injected)
            except ValidationError as exc:
                return ToolResult(ok=False, error=str(exc))
            except SchemaValidationError as exc:
                return ToolResult(ok=False, error=f"{exc.json_path}: {exc.message}")

            loop = asyncio.get_running_loop()
            timeout = self.timeout if self.timeout is not None and self.timeout > 0 else None
            deadline = loop.time() + timeout if timeout is not None else None
            worker_state = None if self.is_async else Future[None]()
            task = asyncio.create_task(self._invoke(call, stopped, worker_state, file_locked))
            while True:
                wait = max(0.0, deadline - loop.time()) if deadline is not None else None
                if signal is not None:
                    wait = _CANCEL_POLL_SECONDS if wait is None else min(_CANCEL_POLL_SECONDS, wait)
                done, _ = await asyncio.wait((task,), timeout=wait)
                if _is_cancelled(signal):
                    interruption = "Tool call interrupted by user"
                    break
                if done:
                    result = task.result()
                    if isinstance(result, ToolResult):
                        return result
                    return ToolResult(ok=True, data=result)
                if deadline is not None and loop.time() >= deadline:
                    interruption = f"Tool '{self.name}' timed out after {timeout}s"
                    break
        except Exception as exc:
            return ToolResult(
                ok=False, error=f"Error executing tool '{self.name}': {exc}"
            )
        finally:
            stopped.set()
            if task is not None:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if on_detach and worker_state is not None and worker_state.running():
                    on_detach(worker_state)

        if worker_state is not None and worker_state.running():
            return ToolResult(
                ok=False,
                error=f"{interruption}. The synchronous function is still running.",
                meta={"worker_still_running": True},
            )
        return ToolResult(ok=False, error=interruption)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """直接调用原函数，跳过工具执行层的校验和超时处理。"""
        return self.func(*args, **kwargs)


@overload
def tool(
    func: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    prompt_snippet: str | None = None,
    prompt_guidelines: Sequence[str] | None = None,
    params_model: type[BaseModel] | None = None,
    raw_schema: dict[str, Any] | None = None,
    timeout: float | None = None,
    is_parallel_safe: bool = False,
    file_resource: Callable[[dict[str, Any]], Path | None] | None = None,
) -> Tool: ...


@overload
def tool(
    func: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    prompt_snippet: str | None = None,
    prompt_guidelines: Sequence[str] | None = None,
    params_model: type[BaseModel] | None = None,
    raw_schema: dict[str, Any] | None = None,
    timeout: float | None = None,
    is_parallel_safe: bool = False,
    file_resource: Callable[[dict[str, Any]], Path | None] | None = None,
) -> Callable[[Callable[..., Any]], Tool]: ...


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    prompt_snippet: str | None = None,
    prompt_guidelines: Sequence[str] | None = None,
    params_model: type[BaseModel] | None = None,
    raw_schema: dict[str, Any] | None = None,
    timeout: float | None = None,
    is_parallel_safe: bool = False,
    file_resource: Callable[[dict[str, Any]], Path | None] | None = None,
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """将函数声明为工具，支持直接使用 @tool 或传入配置。

    默认从带类型标注的固定参数生成模型，缺失标注或使用可变参数会在装饰时失败。
    仅指定 raw_schema 时，函数接收通过 JSON Schema 校验的完整字典。
    同时指定 params_model 时，还会进行模型校验，并按函数签名传参。
    """

    def decorator(f: Callable[..., Any]) -> Tool:
        return Tool(
            func=f,
            name=name,
            description=description,
            prompt_snippet=prompt_snippet,
            prompt_guidelines=prompt_guidelines,
            params_model=params_model,
            raw_schema=raw_schema,
            timeout=timeout,
            is_parallel_safe=is_parallel_safe,
            file_resource=file_resource,
        )

    if func is None:
        return decorator
    return decorator(func)
