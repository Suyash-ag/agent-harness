import asyncio

import pytest
from sqlalchemy import delete, select

from harness.db import Run, Step, make_sessions
from harness.ollama import ChatResponse
from harness.recorder import (
    CannotResume,
    RunRecorder,
    approve_run,
    approved_since_pause,
    ensure_agent_version,
    load_run,
    run_lock,
)
from harness.registry import ToolRegistry, tool
from harness.runtime import SYSTEM_PROMPT, OllamaRuntime, new_run, run

EFFECTS: list[str] = []


@tool("Send an email.", permission="write")
def send_email(to: str) -> str:
    EFFECTS.append(f"email:{to}")
    return f"sent to {to}"


@tool("Delete a repository.", permission="dangerous")
def delete_repo(repo: str) -> str:
    EFFECTS.append(f"delete:{repo}")
    return f"deleted {repo}"


@tool("Look up a user.")
def lookup(name: str) -> str:
    EFFECTS.append(f"lookup:{name}")
    return f"{name} exists"


REGISTRY = ToolRegistry([send_email, delete_repo, lookup])


class Crash(Exception):
    """Stands in for the process being killed: nothing after it gets recorded."""


class ScriptedModel:
    def __init__(self, replies):
        self._replies = iter(replies)

    async def chat(self, messages, tools):
        reply = next(self._replies)
        if isinstance(reply, Exception):
            raise reply
        return ChatResponse(reply, 10, 5, 1)


class CrashAfterTool:
    """Journal that dies right after a tool runs, before its result is committed."""

    def __init__(self, recorder, tool_name):
        self._recorder, self._tool_name = recorder, tool_name

    async def model_replied(self, step):
        await self._recorder.model_replied(step)

    async def tool_started(self, index, name, arguments):
        await self._recorder.tool_started(index, name, arguments)

    async def tool_finished(self, record):
        if record.name == self._tool_name:
            raise Crash
        await self._recorder.tool_finished(record)


def call(tool_name, **arguments):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": tool_name, "arguments": arguments}}],
    }


def answer(text):
    return {"role": "assistant", "content": text}


@pytest.fixture(autouse=True)
def clean_effects():
    EFFECTS.clear()


@pytest.fixture(scope="module", autouse=True)
def require_postgres():
    async def ping():
        engine, _ = make_sessions()
        try:
            async with engine.connect():
                pass
        finally:
            await engine.dispose()

    try:
        asyncio.run(ping())
    except OSError:
        pytest.skip("Postgres not reachable: run `docker compose up -d`")


async def _crash_then_resume(first, crash_tool, then, approve):
    engine, sessions = make_sessions()
    version_id = await ensure_agent_version(
        sessions, "test-model", SYSTEM_PROMPT, REGISTRY.schemas()
    )
    recorder = await RunRecorder.start(sessions, version_id, "task", max_steps=10)
    try:
        before = new_run("task")
        journal = CrashAfterTool(recorder, crash_tool) if crash_tool else recorder
        try:
            await run(
                OllamaRuntime(ScriptedModel(first), REGISTRY), before, 10, 5, journal
            )
        except Crash:
            pass
        else:
            await recorder.record_stop(before.stop)
            await recorder.finish(before)

        _, state, pending = await load_run(sessions, recorder.run_id)
        effects_before_resume = list(EFFECTS)
        rebuilt_messages = list(state.messages)
        again = await RunRecorder.reopen(sessions, recorder.run_id)
        await run(
            OllamaRuntime(ScriptedModel(then), REGISTRY),
            state,
            10,
            5,
            again,
            pending,
            approve,
        )
        async with sessions() as session:
            rows = (
                await session.scalars(
                    select(Step)
                    .where(Step.run_id == recorder.run_id)
                    .order_by(Step.seq)
                )
            ).all()
        return before, state, rebuilt_messages, effects_before_resume, rows
    finally:
        async with sessions.begin() as session:
            await session.execute(delete(Run).where(Run.id == recorder.run_id))
        await engine.dispose()


def test_kill_between_steps_resumes_without_repeating_the_write():
    before, after, rebuilt, _, rows = asyncio.run(
        _crash_then_resume(
            first=[call("send_email", to="a@x.io"), Crash()],
            crash_tool=None,
            then=[answer("emailed")],
            approve=False,
        )
    )
    assert rebuilt == before.messages
    assert after.status == "succeeded" and after.final_answer == "emailed"
    assert EFFECTS == ["email:a@x.io"]
    assert [r.kind for r in rows] == ["llm", "tool", "llm"]


def test_write_tool_that_may_have_run_waits_for_a_human():
    _, after, _, effects, rows = asyncio.run(
        _crash_then_resume(
            first=[call("send_email", to="a@x.io")],
            crash_tool="send_email",
            then=[],
            approve=False,
        )
    )
    assert effects == ["email:a@x.io"]
    assert after.status == "waiting_approval"
    assert "may already have run" in after.stop.detail
    assert EFFECTS == ["email:a@x.io"]
    assert rows[1].kind == "tool" and rows[1].output is None


def test_read_tool_that_may_have_run_is_simply_run_again():
    _, after, _, _, _ = asyncio.run(
        _crash_then_resume(
            first=[call("lookup", name="ana")],
            crash_tool="lookup",
            then=[answer("ana exists")],
            approve=False,
        )
    )
    assert after.status == "succeeded"
    assert EFFECTS == ["lookup:ana", "lookup:ana"]


def test_approved_resume_runs_the_dangerous_call_once():
    before, after, _, effects, rows = asyncio.run(
        _crash_then_resume(
            first=[call("delete_repo", repo="acme/old")],
            crash_tool=None,
            then=[answer("deleted")],
            approve=True,
        )
    )
    assert before.status == "waiting_approval" and effects == []
    assert after.status == "succeeded"
    assert EFFECTS == ["delete:acme/old"]
    assert [r.kind for r in rows] == ["llm", "guard", "tool", "llm"]


def test_finished_run_cannot_be_resumed():
    async def scenario():
        engine, sessions = make_sessions()
        version_id = await ensure_agent_version(sessions, "test-model", "p", [])
        recorder = await RunRecorder.start(sessions, version_id, "task", 3)
        try:
            state = new_run("task")
            state.status = "succeeded"
            await recorder.finish(state)
            with pytest.raises(CannotResume, match="succeeded"):
                await load_run(sessions, recorder.run_id)
        finally:
            async with sessions.begin() as session:
                await session.execute(delete(Run).where(Run.id == recorder.run_id))
            await engine.dispose()

    asyncio.run(scenario())


def test_second_process_cannot_drive_a_locked_run():
    async def scenario():
        engine, _ = make_sessions()
        other, _ = make_sessions()
        run_id = "11111111-1111-1111-1111-111111111111"
        try:
            async with run_lock(engine, run_id):
                with pytest.raises(CannotResume, match="another process"):
                    async with run_lock(other, run_id):
                        pass
            async with run_lock(other, run_id):
                pass
        finally:
            await engine.dispose()
            await other.dispose()

    asyncio.run(scenario())


def test_dashboard_approval_is_recorded_once_and_lets_resume_run_the_call():
    async def scenario():
        engine, sessions = make_sessions()
        version_id = await ensure_agent_version(
            sessions, "test-model", SYSTEM_PROMPT, REGISTRY.schemas()
        )
        recorder = await RunRecorder.start(sessions, version_id, "task", max_steps=10)
        try:
            paused = new_run("task")
            await run(
                OllamaRuntime(
                    ScriptedModel([call("delete_repo", repo="acme/old")]), REGISTRY
                ),
                paused,
                10,
                5,
                recorder,
            )
            await recorder.record_stop(paused.stop)
            await recorder.finish(paused)
            approved_before = await approved_since_pause(sessions, recorder.run_id)
            await approve_run(engine, sessions, recorder.run_id)
            await approve_run(engine, sessions, recorder.run_id)

            _, state, pending = await load_run(sessions, recorder.run_id)
            approved = await approved_since_pause(sessions, recorder.run_id)
            again = await RunRecorder.reopen(sessions, recorder.run_id)
            await run(
                OllamaRuntime(ScriptedModel([answer("deleted")]), REGISTRY),
                state,
                10,
                5,
                again,
                pending,
                approved,
            )
            await again.finish(state)
            with pytest.raises(CannotResume, match="succeeded"):
                await approve_run(engine, sessions, recorder.run_id)
            async with sessions() as session:
                rows = (
                    await session.scalars(
                        select(Step)
                        .where(Step.run_id == recorder.run_id)
                        .order_by(Step.seq)
                    )
                ).all()
            return approved_before, approved, state, rows
        finally:
            async with sessions.begin() as session:
                await session.execute(delete(Run).where(Run.id == recorder.run_id))
            await engine.dispose()

    approved_before, approved, state, rows = asyncio.run(scenario())
    assert (approved_before, approved) == (False, True)
    assert state.status == "succeeded"
    assert EFFECTS == ["delete:acme/old"]
    guards = [r.output["guard"] for r in rows if r.kind == "guard"]
    assert guards == ["needs_approval", "approved"]
