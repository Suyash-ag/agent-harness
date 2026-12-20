import asyncio
import uuid
from collections.abc import Callable
from dataclasses import asdict
from datetime import timedelta

from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from harness.agents import Agent, agent_for_version
from harness.db import Benchmark, Eval, EvalResult, Job
from harness.evals import Case, load_dataset
from harness.execution import CaseOutcome, resume_run, run_case
from harness.recorder import CannotResume

STALE_AFTER = timedelta(minutes=15)
MAX_ATTEMPTS = 3
IDLE_POLL_S = 2.0
RESUME_TIMEOUT_S = 300


# Creates a benchmark with one eval per agent and one queued case job per (eval, case); returns its id.
async def enqueue_benchmark(
    sessions: async_sessionmaker,
    dataset: str,
    version_ids: list[int],
    cases: list[Case],
) -> uuid.UUID:
    async with sessions.begin() as session:
        benchmark = Benchmark(dataset=dataset)
        session.add(benchmark)
        await session.flush()
        for version_id in version_ids:
            row = Eval(
                benchmark_id=benchmark.id,
                dataset=dataset,
                agent_version_id=version_id,
                case_count=len(cases),
                judge_model=None,
            )
            session.add(row)
            await session.flush()
            session.add_all(
                Job(kind="case", eval_id=row.id, case_id=c.id) for c in cases
            )
    return benchmark.id


# Queues a resume of a run, for a worker to pick up after a dashboard approval.
async def enqueue_resume(sessions: async_sessionmaker, run_id: uuid.UUID) -> None:
    async with sessions.begin() as session:
        session.add(Job(kind="resume", run_id=run_id))


# Puts jobs whose worker died back in the queue, or fails them after MAX_ATTEMPTS; returns how many it touched.
async def requeue_stale(sessions: async_sessionmaker) -> int:
    stale = (Job.status == "running") & (Job.started_at < func.now() - STALE_AFTER)
    async with sessions.begin() as session:
        retried = await session.execute(
            update(Job)
            .where(stale, Job.attempts < MAX_ATTEMPTS)
            .values(status="queued")
        )
        failed = await session.execute(
            update(Job)
            .where(stale, Job.attempts >= MAX_ATTEMPTS)
            .values(
                status="failed",
                error="worker died on every attempt",
                finished_at=func.now(),
            )
        )
    return retried.rowcount + failed.rowcount


# Takes the oldest queued job and marks it running; SKIP LOCKED means two workers never get the same job.
async def claim(sessions: async_sessionmaker) -> Job | None:
    next_job = (
        select(Job.id)
        .where(Job.status == "queued")
        .order_by(Job.id)
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    async with sessions.begin() as session:
        return await session.scalar(
            update(Job)
            .where(Job.id == next_job)
            .values(status="running", attempts=Job.attempts + 1, started_at=func.now())
            .returning(Job)
        )


# Saves a case's result and marks its job done in one transaction, then closes the eval if it was the last job.
async def complete_case(
    sessions: async_sessionmaker, job: Job, outcome: CaseOutcome
) -> None:
    failure = outcome.failure
    async with sessions.begin() as session:
        session.add(
            EvalResult(
                eval_id=job.eval_id,
                case_id=job.case_id,
                run_id=outcome.run_id,
                passed=outcome.passed,
                scores=[asdict(s) for s in outcome.scores],
                failure_label=failure.label if failure else None,
                failure_step=failure.step if failure else None,
                failure_detail=failure.detail if failure else None,
            )
        )
        await _finish_job(session, job, "done", outcome.error)


# Marks a job failed for good, or queues it again while it has attempts left.
async def fail(sessions: async_sessionmaker, job: Job, error: str, retry: bool) -> None:
    async with sessions.begin() as session:
        if retry and job.attempts < MAX_ATTEMPTS:
            await session.execute(
                update(Job).where(Job.id == job.id).values(status="queued", error=error)
            )
            return
        await _finish_job(session, job, "failed", error)


# Stamps the job's end, and for a case job closes its eval once no job of that eval is queued or running.
async def _finish_job(session, job: Job, status: str, error: str | None) -> None:
    await session.execute(
        update(Job)
        .where(Job.id == job.id)
        .values(status=status, error=error, finished_at=func.now())
    )
    if job.eval_id is None:
        return
    # Lock the eval first: two workers finishing its last jobs at once would each see the other's as running.
    await session.execute(
        text("SELECT 1 FROM evals WHERE id = :e FOR UPDATE"), {"e": job.eval_id}
    )
    await session.execute(
        text(
            "UPDATE evals SET finished_at = now(), passed = "
            "(SELECT count(*) FROM eval_results WHERE eval_id = :e AND passed) "
            "WHERE id = :e AND finished_at IS NULL AND NOT EXISTS "
            "(SELECT 1 FROM jobs WHERE eval_id = :e AND status IN ('queued', 'running'))"
        ),
        {"e": job.eval_id},
    )


# Runs queued jobs with `concurrency` workers until stopped, or until the queue is empty when exit_when_idle.
async def work(
    engine: AsyncEngine,
    sessions: async_sessionmaker,
    ollama_url: str,
    concurrency: int,
    exit_when_idle: bool,
    report: Callable[[str], None] = print,
) -> None:
    if touched := await requeue_stale(sessions):
        report(f"requeued or failed {touched} stale jobs")
    agents: dict[int, Agent] = {}
    datasets: dict[str, dict[str, Case]] = {}
    building = asyncio.Lock()

    # One cached agent per agent version, built once even when several workers ask at the same time.
    async def agent(version_id: int) -> Agent:
        async with building:
            if version_id not in agents:
                agents[version_id] = await agent_for_version(
                    sessions, version_id, ollama_url
                )
            return agents[version_id]

    # Runs one case job: rebuild its agent and case, run and score it, and save the result.
    async def run_case_job(job: Job) -> None:
        async with sessions() as session:
            row = await session.get(Eval, job.eval_id)
        if row.dataset not in datasets:
            datasets[row.dataset] = {c.id: c for c in load_dataset(row.dataset)}
        outcome = await run_case(
            engine,
            sessions,
            await agent(row.agent_version_id),
            datasets[row.dataset][job.case_id],
        )
        await complete_case(sessions, job, outcome)
        report(
            f"{'✓' if outcome.passed else '✗'} {agents[row.agent_version_id].spec} · {job.case_id}"
        )

    # Resumes an approved run; a run that can no longer resume fails the job without retrying.
    async def run_resume_job(job: Job) -> None:
        try:
            state = await resume_run(
                engine, sessions, job.run_id, False, RESUME_TIMEOUT_S, ollama_url
            )
        except CannotResume as exc:
            await fail(sessions, job, str(exc), retry=False)
            report(f"✗ resume {job.run_id}: {exc}")
            return
        async with sessions.begin() as session:
            await _finish_job(session, job, "done", None)
        report(f"resumed {job.run_id}: {state.status}")

    # One worker: claim, run, repeat; an unexpected error re-queues the job while it has attempts left.
    async def worker() -> None:
        while True:
            job = await claim(sessions)
            if job is None:
                if exit_when_idle:
                    return
                await asyncio.sleep(IDLE_POLL_S)
                continue
            try:
                await (run_case_job if job.kind == "case" else run_resume_job)(job)
            except Exception as exc:  # noqa: BLE001 - one bad job must not stop the worker
                await fail(sessions, job, f"{type(exc).__name__}: {exc}", retry=True)
                report(f"! job {job.id} failed: {type(exc).__name__}: {exc}")

    try:
        await asyncio.gather(*(worker() for _ in range(concurrency)))
    finally:
        for a in agents.values():
            await a.close()
