import asyncio

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from harness.api import app
from harness.db import Benchmark, Eval, Job, Run, make_sessions
from harness.evals import Score
from harness.failures import Failure
from harness.recorder import EvalRecorder, RunRecorder, ensure_agent_version
from harness.registry import ToolResult
from harness.runtime import StepResult, ToolCallRecord, new_run


def reply(number, calls=()):
    return StepResult(
        number=number,
        assistant_message={
            "role": "assistant",
            "content": "",
            "tool_calls": list(calls),
        },
        latency_ms=5,
        tokens_in=10,
        tokens_out=2,
        tool_calls=[],
        final_answer=None,
    )


async def _seed():
    engine, sessions = make_sessions()
    try:
        version_id = await ensure_agent_version(sessions, "test-model", "p", [])
        run = await RunRecorder.start(sessions, version_id, "count bugs", 5)
        await run.model_replied(reply(1))
        await run.tool_started(0, "list_issues", {"repo": "acme/web"})
        await run.tool_finished(
            ToolCallRecord("list_issues", {"repo": "acme/web"}, ToolResult("[]"), 1)
        )
        await run.model_replied(reply(2))
        state = new_run("count bugs")
        state.status, state.final_answer = "succeeded", "3 bugs"
        await run.finish(state)
        evals = await EvalRecorder.start(sessions, "ds", version_id, 1, None)
        await evals.record_case(
            "count",
            run.run_id,
            False,
            [Score("output", False, "said 3")],
            Failure("wrong_output", 2, "said 3"),
        )
        await evals.finish(passed=0)
        return run.run_id, evals.eval_id
    finally:
        await engine.dispose()


async def _cleanup(run_id, eval_id):
    engine, sessions = make_sessions()
    try:
        async with sessions.begin() as session:
            if eval_id:
                await session.execute(delete(Eval).where(Eval.id == eval_id))
            await session.execute(delete(Run).where(Run.id == run_id))
    finally:
        await engine.dispose()


@pytest.fixture(scope="module")
def seeded():
    try:
        ids = asyncio.run(_seed())
    except OSError:
        pytest.skip("Postgres not reachable: run `docker compose up -d`")
    yield ids
    asyncio.run(_cleanup(*ids))


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_run_detail_tags_steps_with_turns_and_carries_its_failure(client, seeded):
    run_id, eval_id = seeded
    body = client.get(f"/api/runs/{run_id}").json()
    assert [(s["seq"], s["turn"], s["kind"]) for s in body["steps"]] == [
        (1, 1, "llm"),
        (2, 1, "tool"),
        (3, 2, "llm"),
    ]
    assert body["tokens"] == 24
    assert body["eval_result"]["eval_id"] == str(eval_id)
    assert body["eval_result"]["failure_label"] == "wrong_output"
    assert body["eval_result"]["failure_step"] == 2


def test_eval_detail_lists_case_results(client, seeded):
    run_id, eval_id = seeded
    body = client.get(f"/api/evals/{eval_id}").json()
    assert (body["dataset"], body["passed"], body["case_count"]) == ("ds", 0, 1)
    assert [(r["case_id"], r["run_id"]) for r in body["results"]] == [
        ("count", str(run_id))
    ]


def test_lists_are_newest_first_and_include_the_new_run_and_eval(client, seeded):
    run_id, eval_id = seeded
    runs = client.get("/api/runs?limit=200").json()
    assert str(run_id) in [r["id"] for r in runs]
    starts = [r["started_at"] for r in runs]
    assert starts == sorted(starts, reverse=True)
    assert str(eval_id) in [e["id"] for e in client.get("/api/evals").json()]


def test_approving_a_finished_run_is_a_conflict(client, seeded):
    run_id, _ = seeded
    response = client.post(f"/api/runs/{run_id}/approve")
    assert response.status_code == 409
    assert "succeeded" in response.json()["detail"]


def test_unknown_ids_are_404(client):
    missing = "00000000-0000-0000-0000-000000000000"
    assert client.get(f"/api/runs/{missing}").status_code == 404
    assert client.get(f"/api/evals/{missing}").status_code == 404
    assert client.post(f"/api/runs/{missing}/approve").status_code == 404


def test_starting_a_benchmark_checks_dataset_and_agents(client):
    bad_agent = client.post(
        "/api/benchmarks", json={"dataset": "github_v1", "agents": ["crewai/x"]}
    )
    assert bad_agent.status_code == 422 and "crewai" in bad_agent.json()["detail"]
    bad_dataset = client.post(
        "/api/benchmarks", json={"dataset": "nope", "agents": ["qwen2.5:7b"]}
    )
    assert bad_dataset.status_code == 422
    too_many = client.post(
        "/api/benchmarks", json={"dataset": "github_v1", "agents": ["m"] * 7}
    )
    assert too_many.status_code == 422


def test_starting_a_benchmark_queues_every_case_for_every_agent(client):
    body = client.post(
        "/api/benchmarks",
        json={"dataset": "github_v1", "agents": ["test-a", "langgraph/test-a@careful"]},
    ).json()
    try:
        assert (body["agents"], body["jobs_done"], body["jobs_total"]) == (2, 0, 48)
        assert sorted(r["agent"] for r in body["rows"]) == [
            "langgraph/test-a@careful",
            "test-a",
        ]
        listed = client.get("/api/benchmarks").json()
        assert body["id"] in [b["id"] for b in listed]
    finally:
        asyncio.run(_delete_benchmark(body["id"]))


async def _delete_benchmark(benchmark_id):
    engine, sessions = make_sessions()
    try:
        async with sessions.begin() as session:
            await session.execute(delete(Benchmark).where(Benchmark.id == benchmark_id))
    finally:
        await engine.dispose()


def test_approving_a_paused_run_queues_one_resume(client):
    async def paused_run():
        engine, sessions = make_sessions()
        try:
            version_id = await ensure_agent_version(sessions, "test-model", "p", [])
            run = await RunRecorder.start(sessions, version_id, "close it", 5)
            await run.model_replied(reply(1))
            state = new_run("close it")
            state.status = "waiting_approval"
            await run.finish(state)
            return run.run_id
        finally:
            await engine.dispose()

    async def resume_jobs(run_id):
        engine, sessions = make_sessions()
        try:
            async with sessions() as session:
                return (
                    await session.scalars(
                        select(Job.status).where(Job.run_id == run_id)
                    )
                ).all()
        finally:
            await engine.dispose()

    run_id = asyncio.run(paused_run())
    try:
        assert client.post(f"/api/runs/{run_id}/approve").status_code == 204
        assert client.post(f"/api/runs/{run_id}/approve").status_code == 204
        assert asyncio.run(resume_jobs(run_id)) == ["queued"]
    finally:
        asyncio.run(_cleanup(run_id, None))
