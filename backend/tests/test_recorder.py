import asyncio

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError

from harness.db import Eval, EvalResult, Run, Step, make_sessions
from harness.evals import Score
from harness.failures import Failure
from harness.recorder import EvalRecorder, RunRecorder, ensure_agent_version
from harness.registry import ToolResult
from harness.runtime import StepResult, ToolCallRecord, new_run

CALLS = [
    ToolCallRecord("calculator", {"expression": "2+2"}, ToolResult("4"), 1),
    ToolCallRecord(
        "get_issue",
        {"repo": "acme/web", "number": 999},
        ToolResult("LookupError: no issue 999", "tool_error"),
        2,
    ),
]


async def _record_tool_step(recorder: RunRecorder) -> None:
    await recorder.model_replied(
        StepResult(
            number=1,
            assistant_message={"role": "assistant", "content": "", "tool_calls": []},
            latency_ms=120,
            tokens_in=50,
            tokens_out=10,
            tool_calls=[],
            final_answer=None,
        )
    )
    for index, call in enumerate(CALLS):
        await recorder.tool_started(index, call.name, call.arguments)
        await recorder.tool_finished(call)


async def _record_then_read(finish: bool):
    engine, sessions = make_sessions()
    try:
        version_id = await ensure_agent_version(sessions, "test-model", "prompt", [])
        recorder = await RunRecorder.start(sessions, version_id, "task", max_steps=3)
        await _record_tool_step(recorder)
        if finish:
            state = new_run("task")
            state.status, state.final_answer = "succeeded", "4"
            await recorder.finish(state)
        async with sessions() as session:
            run = await session.get(Run, recorder.run_id)
            steps = (
                await session.scalars(
                    select(Step)
                    .where(Step.run_id == recorder.run_id)
                    .order_by(Step.seq)
                )
            ).all()
            sql_null_inputs = await session.scalar(
                select(func.count())
                .select_from(Step)
                .where(Step.run_id == recorder.run_id, Step.input.is_(None))
            )
        async with sessions.begin() as session:
            await session.execute(delete(Run).where(Run.id == recorder.run_id))
        return run, steps, sql_null_inputs
    finally:
        await engine.dispose()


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


def test_step_rows_are_committed_before_run_finishes():
    run, steps, sql_null_inputs = asyncio.run(_record_then_read(finish=False))
    assert run.status == "running" and run.finished_at is None
    assert [(s.seq, s.kind) for s in steps] == [(1, "llm"), (2, "tool"), (3, "tool")]
    assert steps[0].tokens_in == 50
    assert sql_null_inputs == 1
    assert steps[2].error_kind == "tool_error"
    assert steps[2].input == {
        "name": "get_issue",
        "arguments": {"repo": "acme/web", "number": 999},
        "key": f"{run.id}:1:1",
    }
    assert steps[2].output == {"output": "LookupError: no issue 999"}


def test_finish_stamps_status_answer_and_time():
    run, _, _ = asyncio.run(_record_then_read(finish=True))
    assert run.status == "succeeded"
    assert run.final_answer == "4"
    assert run.finished_at is not None


def test_same_config_reuses_agent_version():
    async def twice():
        engine, sessions = make_sessions()
        try:
            a = await ensure_agent_version(sessions, "test-model", "prompt", [])
            b = await ensure_agent_version(sessions, "test-model", "prompt", [])
            c = await ensure_agent_version(sessions, "test-model", "other prompt", [])
            return a, b, c
        finally:
            await engine.dispose()

    a, b, c = asyncio.run(twice())
    assert a == b != c


def test_eval_results_are_saved_with_their_failure_label():
    async def record():
        engine, sessions = make_sessions()
        try:
            version_id = await ensure_agent_version(sessions, "test-model", "p", [])
            run = await RunRecorder.start(sessions, version_id, "task", max_steps=3)
            evals = await EvalRecorder.start(sessions, "ds", version_id, 2, None)
            await evals.record_case(
                "ok", run.run_id, True, [Score("status", True, "succeeded")], None
            )
            await evals.record_case(
                "bad",
                run.run_id,
                False,
                [Score("output", False, "said 8")],
                Failure("wrong_output", 2, "said 8"),
            )
            unlabelled_failure = None
            try:
                await evals.record_case("no-label", run.run_id, False, [], None)
            except IntegrityError as exc:
                unlabelled_failure = exc
            await evals.finish(passed=1)
            async with sessions() as session:
                saved = await session.get(Eval, evals.eval_id)
                rows = (
                    await session.scalars(
                        select(EvalResult)
                        .where(EvalResult.eval_id == evals.eval_id)
                        .order_by(EvalResult.case_id)
                    )
                ).all()
            async with sessions.begin() as session:
                await session.execute(delete(Eval).where(Eval.id == evals.eval_id))
                await session.execute(delete(Run).where(Run.id == run.run_id))
            return saved, rows, unlabelled_failure
        finally:
            await engine.dispose()

    saved, rows, unlabelled_failure = asyncio.run(record())
    assert saved.passed == 1 and saved.finished_at is not None
    assert [(r.case_id, r.passed, r.failure_label, r.failure_step) for r in rows] == [
        ("bad", False, "wrong_output", 2),
        ("ok", True, None, None),
    ]
    assert rows[0].scores == [
        {"scorer": "output", "passed": False, "detail": "said 8", "metrics": {}}
    ]
    assert "eval_results_failed_has_label" in str(unlabelled_failure)
