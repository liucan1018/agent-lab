"""编码助手产品层端到端与单元测试（工具集、审批门禁、装配门面、终端渲染与 CLI 命令）。"""

from __future__ import annotations

import asyncio
import io
import sys
from pathlib import Path

import pytest

from agent_lab import (
    CodingAssistant,
    CodingAssistantConfig,
    TerminalRenderer,
    create_coding_tools,
    is_dangerous_command,
)
from agent_lab.cli import handle_slash_command, run_turn
from tests.core.fakes import FakeLLM
from core.ecosystem import AgentEcosystem
from core.events import AgentEnd, MessageUpdate, ToolExecutionEnd
from core.loop import CancellationToken
from llm.models import Message, Response, StreamChunk, ToolCall


def test_coding_tools_workspace_operations_and_sandbox(tmp_path: Path) -> None:
    async def run() -> None:
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "secret").write_text("ignored", encoding="utf-8")

        tools = {t.name: t for t in create_coding_tools(tmp_path)}
        assert {"ls", "find", "grep", "read_file", "edit_file", "write_file", "bash"} <= set(tools)

        # ls / find 忽略 .git
        ls_res = await tools["ls"].execute({})
        assert ls_res.ok and "src/" in str(ls_res.data) and ".git" not in str(ls_res.data)

        find_res = await tools["find"].execute({"pattern": "*.py"})
        assert find_res.ok and "src/app.py" in str(find_res.data)

        # grep 搜索代码
        grep_res = await tools["grep"].execute({"pattern": "def add"})
        assert grep_res.ok and "src/app.py:1:" in str(grep_res.data)

        # read_file 带行号读取
        read_res = await tools["read_file"].execute({"path": "src/app.py"})
        assert read_res.ok and "1 | def add(a, b):" in str(read_res.data)

        # edit_file 精确替换并输出 unified diff
        edit_res = await tools["edit_file"].execute(
            {"path": "src/app.py", "old_text": "return a + b", "new_text": "return a * b"}
        )
        assert edit_res.ok and "+    return a * b" in str(edit_res.data)
        assert "return a * b" in (tmp_path / "src" / "app.py").read_text(encoding="utf-8")

        # write_file 创建新文件
        write_res = await tools["write_file"].execute(
            {"path": "notes/readme.txt", "content": "hello world\n"}
        )
        assert write_res.ok and (tmp_path / "notes" / "readme.txt").read_text(encoding="utf-8") == "hello world\n"

        # 路径穿越防护
        escape_res = await tools["read_file"].execute({"path": "../outside.txt"})
        assert not escape_res.ok and "escapes the workspace" in str(escape_res.error)

        # bash 执行命令
        bash_res = await tools["bash"].execute({"command": f'"{sys.executable}" -c "print(6 * 7)"'})
        assert bash_res.ok and "42" in str(bash_res.data)

        # bash 取消前即拦截
        token = CancellationToken()
        token.cancel()
        cancelled_res = await tools["bash"].execute({"command": "echo hi"}, signal=token)
        assert not cancelled_res.ok and "interrupted" in str(cancelled_res.error).lower()

    asyncio.run(run())


def test_dangerous_command_detection_and_approval_policy(tmp_path: Path) -> None:
    assert is_dangerous_command("rm -rf /tmp/foo")
    assert is_dangerous_command("git reset --hard HEAD~1")
    assert not is_dangerous_command("pytest -q")

    async def run() -> None:
        # safe 模式下无确认回调时拦截危险命令
        llm = FakeLLM([
            Response(
                content="",
                model="fake",
                tool_calls=[ToolCall(id="c1", name="bash", args={"command": "rm -rf ./tmp"})],
                finish_reason="tool_calls",
            ),
            Response(content="Blocked safely.", model="fake", finish_reason="stop"),
        ])
        assistant = CodingAssistant(
            CodingAssistantConfig(workspace=tmp_path, approval="safe"),
            llm=llm,
            ecosystem=AgentEcosystem.empty(),
            confirm_fn=None,
        )
        events = [ev async for ev in assistant.prompt_stream("clean everything")]
        tool_ends = [ev for ev in events if isinstance(ev, ToolExecutionEnd)]
        assert len(tool_ends) == 1
        assert tool_ends[0].is_error is True
        assert "blocked" in tool_ends[0].result.lower()

        # ask 模式下通过 confirm_fn 放行写操作
        asked: list[str] = []
        llm2 = FakeLLM([
            Response(
                content="",
                model="fake",
                tool_calls=[
                    ToolCall(id="c2", name="write_file", args={"path": "demo.txt", "content": "ok"})
                ],
                finish_reason="tool_calls",
            ),
            Response(content="File written.", model="fake", finish_reason="stop"),
        ])
        assistant2 = CodingAssistant(
            CodingAssistantConfig(workspace=tmp_path, approval="ask"),
            llm=llm2,
            ecosystem=AgentEcosystem.empty(),
            confirm_fn=lambda hook: (asked.append(hook.tool_name) or True),
        )
        answer = await assistant2.run("write demo.txt")
        assert answer == "File written."
        assert asked == ["write_file"]
        assert (tmp_path / "demo.txt").read_text(encoding="utf-8") == "ok"

    asyncio.run(run())


def test_end_to_end_coding_assistant_with_terminal_renderer_and_slash_commands(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("Always keep functions small.\n", encoding="utf-8")
    (tmp_path / "hello.py").write_text("x = 1\n", encoding="utf-8")

    async def run() -> None:
        llm = FakeLLM([
            Response(
                content="Let me inspect hello.py first.",
                reasoning_content="Need to read hello.py before editing.",
                model="fake",
                tool_calls=[ToolCall(id="t1", name="read_file", args={"path": "hello.py"})],
                finish_reason="tool_calls",
            ),
            Response(
                content="Updating x to 2.",
                model="fake",
                tool_calls=[
                    ToolCall(
                        id="t2",
                        name="edit_file",
                        args={"path": "hello.py", "old_text": "x = 1", "new_text": "x = 2"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            Response(content="Done! Updated hello.py.", model="fake", finish_reason="stop"),
        ])

        assistant = CodingAssistant(
            CodingAssistantConfig(workspace=tmp_path, approval="auto"),
            llm=llm,
            ecosystem=AgentEcosystem.empty(),
        )
        # 验证 AGENTS.md 已注入系统提示词
        assert assistant.agent.system_prompt is not None
        assert "Always keep functions small." in assistant.agent.system_prompt
        assert "<tools>" in assistant.agent.system_prompt

        buf = io.StringIO()
        renderer = TerminalRenderer(stream=buf, color=False)
        end_ev = await run_turn(assistant, "Change x to 2 in hello.py", renderer)

        assert isinstance(end_ev, AgentEnd)
        assert end_ev.stop_reason == "end_turn"
        assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x = 2\n"

        output = buf.getvalue()
        assert "▸ read_file" in output
        assert "▸ edit_file" in output
        assert "+x = 2" in output
        assert "Done! Updated hello.py." in output

        # 验证思考过程流式渲染
        think_buf = io.StringIO()
        think_renderer = TerminalRenderer(stream=think_buf, color=False)
        think_renderer.handle_event(
            MessageUpdate(
                message=Message(role="assistant", content=""),
                chunk=StreamChunk(content="", metadata={"reasoning_content": "checking imports"}),
            )
        )
        think_renderer.handle_event(
            MessageUpdate(
                message=Message(role="assistant", content="Ready."),
                chunk=StreamChunk(content="Ready."),
            )
        )
        assert "[thinking] checking imports\nReady." in think_buf.getvalue()

        # 验证 REPL 斜杠命令
        cmd_buf = io.StringIO()
        assert await handle_slash_command("/tools", assistant, cmd_buf) is False
        assert "read_file" in cmd_buf.getvalue()
        assert await handle_slash_command("/sessions", assistant, cmd_buf) is False
        assert assistant.session.id in cmd_buf.getvalue()
        assert await handle_slash_command("/exit", assistant, cmd_buf) is True

    asyncio.run(run())


def test_tools_pruning_strict_utf8_crlf_and_bounded_bash(tmp_path: Path) -> None:
    async def run() -> None:
        # 1. find / grep 剪枝跳过 node_modules 与 .venv
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "main.py").write_text("TOKEN = 'visible'\n", encoding="utf-8")
        (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
        (tmp_path / "node_modules" / "pkg" / "leak.py").write_text("TOKEN = 'ignored'\n", encoding="utf-8")
        (tmp_path / ".venv" / "lib").mkdir(parents=True)
        (tmp_path / ".venv" / "lib" / "leak.py").write_text("TOKEN = 'ignored'\n", encoding="utf-8")

        tools = {t.name: t for t in create_coding_tools(tmp_path)}
        find_res = await tools["find"].execute({"pattern": "*.py"})
        assert find_res.ok
        assert "src/main.py" in str(find_res.data)
        assert "node_modules" not in str(find_res.data)
        assert ".venv" not in str(find_res.data)

        grep_res = await tools["grep"].execute({"pattern": "TOKEN"})
        assert grep_res.ok
        assert "src/main.py:1:" in str(grep_res.data)
        assert "ignored" not in str(grep_res.data)

        # 2. edit_file 拒绝非 UTF-8 文件以免静默损坏，同时保留原字节不变
        gbk_bytes = "中文内容\nhello = 1\n".encode("gbk")
        gbk_path = tmp_path / "legacy.txt"
        gbk_path.write_bytes(gbk_bytes)
        bad_edit = await tools["edit_file"].execute(
            {"path": "legacy.txt", "old_text": "hello = 1", "new_text": "hello = 2"}
        )
        assert not bad_edit.ok
        assert "non-utf-8" in str(bad_edit.error).lower()
        assert gbk_path.read_bytes() == gbk_bytes

        # 3. edit_file 兼容 CRLF 文件并保留原 CRLF 换行符
        crlf_path = tmp_path / "win.py"
        crlf_path.write_bytes(b"a = 1\r\nb = 2\r\nc = 3\r\n")
        ok_edit = await tools["edit_file"].execute(
            {"path": "win.py", "old_text": "a = 1\nb = 2", "new_text": "a = 10\nb = 20"}
        )
        assert ok_edit.ok
        assert crlf_path.read_bytes() == b"a = 10\r\nb = 20\r\nc = 3\r\n"

        # 4. bash 对超大 stdout 执行有界缓冲截断
        big_cmd = f'"{sys.executable}" -c "print(\'A\' * 350000)"'
        bash_res = await tools["bash"].execute({"command": big_cmd})
        assert bash_res.ok
        assert "truncated" in str(bash_res.data).lower() or "omitted" in str(bash_res.data).lower()

    asyncio.run(run())


def test_cli_skills_command_and_graceful_cancel(tmp_path: Path) -> None:
    skill_dir = tmp_path / ".agents" / "skills" / "review"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: review\ndescription: Code review helper\n---\nCheck edge cases carefully.\n",
        encoding="utf-8",
    )

    async def run() -> None:
        llm = FakeLLM([Response(content="Reviewed cleanly.", model="fake", finish_reason="stop")])
        assistant = CodingAssistant(
            CodingAssistantConfig(workspace=tmp_path, approval="auto"),
            llm=llm,
        )
        buf = io.StringIO()
        assert await handle_slash_command("/skills", assistant, buf) is False
        assert "review: Code review helper" in buf.getvalue()

        assert await handle_slash_command("/skill review check app.py", assistant, buf) is False
        assert "Reviewed cleanly." in buf.getvalue()
        assert '<skill name="review"' in llm.calls[0]["messages"][-1].text_content

        # 模拟任务被 CancelledError 中断时 run_turn 优雅中止而非向外崩溃
        class CancellingAssistant(CodingAssistant):
            async def prompt_stream(self, user_input):
                raise asyncio.CancelledError
                yield  # pragma: no cover

        canc_assistant = CancellingAssistant(
            CodingAssistantConfig(workspace=tmp_path, approval="auto"),
            llm=FakeLLM([]),
            ecosystem=AgentEcosystem.empty(),
        )
        cancel_buf = io.StringIO()
        renderer = TerminalRenderer(stream=cancel_buf, color=False)
        res = await run_turn(canc_assistant, "long task", renderer)
        assert res is None
        assert "[interrupted]" in cancel_buf.getvalue()
        await assistant.aclose()
        await canc_assistant.aclose()

    asyncio.run(run())
