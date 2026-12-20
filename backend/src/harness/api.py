import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select

from harness.agents import AgentSpec, BadAgentSpec, label, prepare_agent
from harness.compare import VersionScore, compare
from harness.db import (
    AgentVersion,
    Benchmark,
    Eval,
    EvalResult,
    Job,
    Run,
    Step,
    make_sessions,
)
from harness.evals import load_dataset
from harness.queue import enqueue_benchmark, enqueue_resume
from harness.recorder import CannotResume, approve_run

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MAX_AGENTS = 6


# A run as it appears in the runs list.
class RunSummary(BaseModel):
    id: uuid.UUID
    task: str
    status: str
    agent: str
    tokens: int
    started_at: datetime
    finished_at: datetime | None


# One saved step; turn is the agent turn it belongs to (the Nth model reply), which failure labels point at.
class StepOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    seq: int
    turn: int
    kind: str
    input: dict | None
    output: dict | None
    error_kind: str | None
    latency_ms: int
    tokens_in: int | None
    tokens_out: int | None


# One case of an eval: pass/fail, its scores, and the failure label and turn when it failed.
class EvalResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    eval_id: uuid.UUID
    case_id: str
    run_id: uuid.UUID
    passed: bool
    scores: list[dict]
    failure_label: str | None
    failure_step: int | None
    failure_detail: str | None


# A run with every step and, if it ran as an eval case, that case's result.
class RunDetail(RunSummary):
    max_steps: int
    final_answer: str | None
    error: str | None
    steps: list[StepOut]
    eval_result: EvalResultOut | None


# An eval as it appears in the evals list; passed is null until it finishes.
class EvalSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    benchmark_id: uuid.UUID | None
    dataset: str
    agent: str
    judge_model: str | None
    case_count: int
    passed: int | None
    started_at: datetime
    finished_at: datetime | None


# An eval with the result of every case.
class EvalDetail(EvalSummary):
    results: list[EvalResultOut]


# A benchmark in the list: its dataset and how far its jobs have got.
class BenchmarkSummary(BaseModel):
    id: uuid.UUID
    dataset: str
    created_at: datetime
    agents: int
    jobs_done: int
    jobs_total: int


# A benchmark with one comparison row per agent version.
class BenchmarkDetail(BenchmarkSummary):
    rows: list[VersionScore]


# What the dashboard sends to start a benchmark.
class NewBenchmark(BaseModel):
    dataset: str = Field(min_length=1, max_length=100)
    agents: list[str] = Field(min_length=1, max_length=MAX_AGENTS)


# Opens the database pool when the app starts and closes it when the app stops.
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.engine, app.state.sessions = make_sessions()
    yield
    await app.state.engine.dispose()


app = FastAPI(title="Agent Harness", lifespan=lifespan)

TOKENS = (
    select(
        Step.run_id,
        func.coalesce(func.sum(Step.tokens_in + Step.tokens_out), 0).label("tokens"),
    )
    .group_by(Step.run_id)
    .subquery()
)


# Newest runs first, with the agent each used and the tokens it spent.
@app.get("/api/runs")
async def list_runs(request: Request, limit: int = 100) -> list[RunSummary]:
    query = (
        select(Run, AgentVersion, func.coalesce(TOKENS.c.tokens, 0))
        .join(AgentVersion)
        .outerjoin(TOKENS, TOKENS.c.run_id == Run.id)
        .order_by(Run.started_at.desc())
        .limit(min(limit, 500))
    )
    async with request.app.state.sessions() as session:
        rows = (await session.execute(query)).all()
    return [_run_summary(run, version, tokens) for run, version, tokens in rows]


# One run with its steps in order, each tagged with its turn, plus its eval case result if it has one.
@app.get("/api/runs/{run_id}")
async def get_run(request: Request, run_id: uuid.UUID) -> RunDetail:
    async with request.app.state.sessions() as session:
        found = (
            await session.execute(
                select(Run, AgentVersion).join(AgentVersion).where(Run.id == run_id)
            )
        ).first()
        if found is None:
            raise HTTPException(404, f"no run {run_id}")
        run, version = found
        steps = (
            await session.scalars(
                select(Step).where(Step.run_id == run_id).order_by(Step.seq)
            )
        ).all()
        result = await session.scalar(
            select(EvalResult)
            .join(Eval)
            .where(EvalResult.run_id == run_id)
            .order_by(Eval.started_at.desc())
            .limit(1)
        )
    turn, out = 0, []
    for step in steps:
        turn += step.kind == "llm"
        out.append(
            StepOut(
                turn=turn,
                **{f: getattr(step, f) for f in StepOut.model_fields if f != "turn"},
            )
        )
    tokens = sum((s.tokens_in or 0) + (s.tokens_out or 0) for s in steps)
    return RunDetail(
        **_run_summary(run, version, tokens).model_dump(),
        max_steps=run.max_steps,
        final_answer=run.final_answer,
        error=run.error,
        steps=out,
        eval_result=EvalResultOut.model_validate(result) if result else None,
    )


# Records a human approval for a paused run and queues its resume for a worker.
@app.post("/api/runs/{run_id}/approve", status_code=204)
async def approve(request: Request, run_id: uuid.UUID) -> None:
    sessions = request.app.state.sessions
    try:
        newly_approved = await approve_run(request.app.state.engine, sessions, run_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except CannotResume as exc:
        raise HTTPException(409, str(exc)) from exc
    if newly_approved:
        await enqueue_resume(sessions, run_id)


JOB_COUNTS = (
    select(
        Eval.benchmark_id,
        func.count(func.distinct(Eval.id)).label("agents"),
        func.count(Job.id).filter(Job.status.in_(("done", "failed"))).label("done"),
        func.count(Job.id).label("total"),
    )
    .outerjoin(Job, Job.eval_id == Eval.id)
    .group_by(Eval.benchmark_id)
    .subquery()
)


# Newest benchmarks first, with how many of their jobs are finished.
@app.get("/api/benchmarks")
async def list_benchmarks(request: Request) -> list[BenchmarkSummary]:
    query = (
        select(Benchmark, JOB_COUNTS)
        .join(JOB_COUNTS, JOB_COUNTS.c.benchmark_id == Benchmark.id)
        .order_by(Benchmark.created_at.desc())
        .limit(100)
    )
    async with request.app.state.sessions() as session:
        rows = (await session.execute(query)).all()
    return [_benchmark_summary(r) for r in rows]


# One benchmark: a comparison row per agent version, best pass rate first.
@app.get("/api/benchmarks/{benchmark_id}")
async def get_benchmark(request: Request, benchmark_id: uuid.UUID) -> BenchmarkDetail:
    sessions = request.app.state.sessions
    async with sessions() as session:
        row = (
            await session.execute(
                select(Benchmark, JOB_COUNTS)
                .join(JOB_COUNTS, JOB_COUNTS.c.benchmark_id == Benchmark.id)
                .where(Benchmark.id == benchmark_id)
            )
        ).first()
    if row is None:
        raise HTTPException(404, f"no benchmark {benchmark_id}")
    return BenchmarkDetail(
        **_benchmark_summary(row).model_dump(),
        rows=await compare(sessions, benchmark_id),
    )


# Queues a dataset against each agent for the worker; checks the dataset and every agent spec first.
@app.post("/api/benchmarks", status_code=201)
async def start_benchmark(request: Request, body: NewBenchmark) -> BenchmarkDetail:
    try:
        cases = load_dataset(body.dataset)
        specs = [AgentSpec.parse(a.strip()) for a in body.agents]
    except (FileNotFoundError, BadAgentSpec) as exc:
        raise HTTPException(422, str(exc)) from exc
    sessions = request.app.state.sessions
    version_ids = []
    for spec in specs:
        agent = await prepare_agent(sessions, spec, OLLAMA_URL)
        version_ids.append(agent.version_id)
        await agent.close()
    benchmark_id = await enqueue_benchmark(sessions, body.dataset, version_ids, cases)
    return await get_benchmark(request, benchmark_id)


# Newest evals first.
@app.get("/api/evals")
async def list_evals(request: Request, limit: int = 100) -> list[EvalSummary]:
    query = (
        select(Eval, AgentVersion)
        .join(AgentVersion)
        .order_by(Eval.started_at.desc())
        .limit(min(limit, 500))
    )
    async with request.app.state.sessions() as session:
        rows = (await session.execute(query)).all()
    return [_eval_summary(e, version) for e, version in rows]


# One eval with every case result, in dataset order.
@app.get("/api/evals/{eval_id}")
async def get_eval(request: Request, eval_id: uuid.UUID) -> EvalDetail:
    async with request.app.state.sessions() as session:
        found = (
            await session.execute(
                select(Eval, AgentVersion).join(AgentVersion).where(Eval.id == eval_id)
            )
        ).first()
        if found is None:
            raise HTTPException(404, f"no eval {eval_id}")
        results = (
            await session.scalars(
                select(EvalResult)
                .where(EvalResult.eval_id == eval_id)
                .order_by(EvalResult.id)
            )
        ).all()
    return EvalDetail(
        **_eval_summary(*found).model_dump(),
        results=[EvalResultOut.model_validate(r) for r in results],
    )


# The short agent label of a stored version, e.g. langgraph/qwen2.5:7b@careful.
def _agent(version: AgentVersion) -> str:
    return label(version.runtime, version.model, version.system_prompt)


# Builds the list view of a run from its row, agent version and token total.
def _run_summary(run: Run, version: AgentVersion, tokens: int) -> RunSummary:
    return RunSummary(
        id=run.id,
        task=run.task,
        status=run.status,
        agent=_agent(version),
        tokens=tokens,
        started_at=run.started_at,
        finished_at=run.finished_at,
    )


# Builds the list view of an eval from its row and agent version.
def _eval_summary(row: Eval, version: AgentVersion) -> EvalSummary:
    return EvalSummary(
        id=row.id,
        benchmark_id=row.benchmark_id,
        dataset=row.dataset,
        agent=_agent(version),
        judge_model=row.judge_model,
        case_count=row.case_count,
        passed=row.passed,
        started_at=row.started_at,
        finished_at=row.finished_at,
    )


# Builds the list view of a benchmark from its row joined with its job counts.
def _benchmark_summary(row) -> BenchmarkSummary:
    return BenchmarkSummary(
        id=row.Benchmark.id,
        dataset=row.Benchmark.dataset,
        created_at=row.Benchmark.created_at,
        agents=row.agents,
        jobs_done=row.done,
        jobs_total=row.total,
    )
