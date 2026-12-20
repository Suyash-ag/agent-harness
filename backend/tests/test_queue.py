import asyncio

import pytest
from sqlalchemy import delete, select, update

from harness import queue
from harness.agents import Agent, AgentSpec
from harness.compare import compare
from harness.db import Benchmark, Eval, EvalResult, Job, Run, make_sessions
from harness.evals import Case
from harness.ollama import ChatResponse
from harness.recorder import ensure_agent_version
from harness.runtime import SYSTEM_PROMPT, OllamaRuntime
from harness.tools import default_registry

CASES = [
    Case(id="sum", input="What is 2+3?", expected_output=[{"contains": "5"}]),
    Case(id="product", input="What is 2*3?", expected_output=[{"contains": "6"}]),
]


class Calculator:
    """Scripted model: one calculator call, then an answer built from the tool result."""

    async def chat(self, messages, tools):
        if messages[-1]["role"] == "user":
            expression = messages[-1]["content"].removeprefix("What is ").rstrip("?")
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "calculator",
                            "arguments": {"expression": expression},
                        }
                    }
                ],
            }
        else:
            message = {
                "role": "assistant",
                "content": f"It is {messages[-1]['content']}.",
            }
        return ChatResponse(message, 10, 5, 1)

    async def aclose(self):
        pass


@pytest.fixture
def db():
    async def connect():
        engine, sessions = make_sessions()
        try:
            return await ensure_agent_version(
                sessions, "test-model", SYSTEM_PROMPT, default_registry().schemas()
            )
        finally:
            await engine.dispose()

    try:
        version = asyncio.run(connect())
    except OSError:
        pytest.skip("Postgres not reachable: run `docker compose up -d`")
    created: list = []
    yield version, created

    async def cleanup():
        engine, sessions = make_sessions()
        async with sessions.begin() as session:
            for benchmark_id in created:
                runs = (
                    select(EvalResult.run_id)
                    .join(Eval)
                    .where(Eval.benchmark_id == benchmark_id)
                )
                await session.execute(delete(Run).where(Run.id.in_(runs)))
                await session.execute(
                    delete(Benchmark).where(Benchmark.id == benchmark_id)
                )
        await engine.dispose()

    asyncio.run(cleanup())


def scenario(body):
    """Runs body(engine, sessions) in a fresh event loop with its own connection pool."""

    async def wrapper():
        engine, sessions = make_sessions()
        try:
            return await body(engine, sessions)
        finally:
            await engine.dispose()

    return asyncio.run(wrapper())


def test_two_workers_never_claim_the_same_job(db):
    version, created = db

    async def body(engine, sessions):
        benchmark = await queue.enqueue_benchmark(sessions, "ds", [version], CASES)
        created.append(benchmark)
        a, b = await asyncio.gather(queue.claim(sessions), queue.claim(sessions))
        return a, b

    a, b = scenario(body)
    assert {a.case_id, b.case_id} == {"sum", "product"}
    assert a.status == b.status == "running" and a.attempts == b.attempts == 1


def test_eval_closes_only_when_its_last_job_finishes(db):
    version, created = db

    async def body(engine, sessions):
        benchmark = await queue.enqueue_benchmark(sessions, "ds", [version], CASES)
        created.append(benchmark)
        first = await queue.claim(sessions)
        await queue.fail(sessions, first, "boom", retry=False)
        async with sessions() as session:
            after_first = (
                await session.scalars(
                    select(Eval).where(Eval.benchmark_id == benchmark)
                )
            ).one()
        second = await queue.claim(sessions)
        await queue.fail(sessions, second, "boom", retry=False)
        async with sessions() as session:
            after_both = (
                await session.scalars(
                    select(Eval).where(Eval.benchmark_id == benchmark)
                )
            ).one()
        return after_first, after_both

    after_first, after_both = scenario(body)
    assert after_first.finished_at is None
    assert after_both.finished_at is not None and after_both.passed == 0


def test_job_of_a_dead_worker_is_requeued_then_failed_after_max_attempts(db):
    version, created = db

    async def body(engine, sessions):
        benchmark = await queue.enqueue_benchmark(sessions, "ds", [version], CASES[:1])
        created.append(benchmark)
        statuses = []
        for _ in range(queue.MAX_ATTEMPTS):
            job = await queue.claim(sessions)
            async with sessions.begin() as session:
                await session.execute(
                    update(Job)
                    .where(Job.id == job.id)
                    .values(started_at=Job.started_at - queue.STALE_AFTER * 2)
                )
            await queue.requeue_stale(sessions)
            async with sessions() as session:
                statuses.append((await session.get(Job, job.id)).status)
        return statuses

    assert scenario(body) == ["queued", "queued", "failed"]


def test_worker_runs_every_case_and_the_comparison_adds_up(db, monkeypatch):
    version, created = db

    async def scripted_agent(sessions_, version_id, ollama_url):
        spec = AgentSpec("ollama", "test-model")
        return Agent(
            spec,
            OllamaRuntime(Calculator(), default_registry()),
            version_id,
            Calculator().aclose,
        )

    monkeypatch.setattr(queue, "agent_for_version", scripted_agent)
    monkeypatch.setattr(queue, "load_dataset", lambda name: CASES)

    async def body(engine, sessions):
        benchmark = await queue.enqueue_benchmark(sessions, "ds", [version], CASES)
        created.append(benchmark)
        await queue.work(
            engine,
            sessions,
            "unused",
            2,
            exit_when_idle=True,
            report=lambda _: None,
        )
        async with sessions() as session:
            jobs = (
                await session.scalars(
                    select(Job.status).join(Eval).where(Eval.benchmark_id == benchmark)
                )
            ).all()
        return jobs, await compare(sessions, benchmark)

    jobs, rows = scenario(body)
    assert jobs == ["done", "done"]
    [row] = rows
    assert (row.agent, row.done, row.passed, row.cases) == ("test-model", 2, 2, 2)
    assert row.avg_turns == 2.0 and row.avg_tokens == 30.0
    assert row.labels == {}
