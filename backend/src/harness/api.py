import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, select

from harness.db import AgentVersion, Eval, EvalResult, Run, Step, make_sessions
from harness.recorder import CannotResume, approve_run


# A run as it appears in the runs list.
class RunSummary(BaseModel):
    id: uuid.UUID
    task: str
    status: str
    model: str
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
    dataset: str
    model: str
    judge_model: str | None
    case_count: int
    passed: int | None
    started_at: datetime
    finished_at: datetime | None


# An eval with the result of every case.
class EvalDetail(EvalSummary):
    results: list[EvalResultOut]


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


# Newest runs first, with the model each used and the tokens it spent.
@app.get("/api/runs")
async def list_runs(request: Request, limit: int = 100) -> list[RunSummary]:
    query = (
        select(Run, AgentVersion.model, func.coalesce(TOKENS.c.tokens, 0))
        .join(AgentVersion)
        .outerjoin(TOKENS, TOKENS.c.run_id == Run.id)
        .order_by(Run.started_at.desc())
        .limit(min(limit, 500))
    )
    async with request.app.state.sessions() as session:
        rows = (await session.execute(query)).all()
    return [_run_summary(run, model, tokens) for run, model, tokens in rows]


# One run with its steps in order, each tagged with its turn, plus its eval case result if it has one.
@app.get("/api/runs/{run_id}")
async def get_run(request: Request, run_id: uuid.UUID) -> RunDetail:
    async with request.app.state.sessions() as session:
        found = (
            await session.execute(
                select(Run, AgentVersion.model)
                .join(AgentVersion)
                .where(Run.id == run_id)
            )
        ).first()
        if found is None:
            raise HTTPException(404, f"no run {run_id}")
        run, model = found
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
        **_run_summary(run, model, tokens).model_dump(),
        max_steps=run.max_steps,
        final_answer=run.final_answer,
        error=run.error,
        steps=out,
        eval_result=EvalResultOut.model_validate(result) if result else None,
    )


# Records a human approval for a paused run; `harness resume <id>` then runs the calls it waits on.
@app.post("/api/runs/{run_id}/approve", status_code=204)
async def approve(request: Request, run_id: uuid.UUID) -> None:
    try:
        await approve_run(request.app.state.engine, request.app.state.sessions, run_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except CannotResume as exc:
        raise HTTPException(409, str(exc)) from exc


# Newest evals first.
@app.get("/api/evals")
async def list_evals(request: Request, limit: int = 100) -> list[EvalSummary]:
    query = (
        select(Eval, AgentVersion.model)
        .join(AgentVersion)
        .order_by(Eval.started_at.desc())
        .limit(min(limit, 500))
    )
    async with request.app.state.sessions() as session:
        rows = (await session.execute(query)).all()
    return [_eval_summary(e, model) for e, model in rows]


# One eval with every case result, in dataset order.
@app.get("/api/evals/{eval_id}")
async def get_eval(request: Request, eval_id: uuid.UUID) -> EvalDetail:
    async with request.app.state.sessions() as session:
        found = (
            await session.execute(
                select(Eval, AgentVersion.model)
                .join(AgentVersion)
                .where(Eval.id == eval_id)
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


# Builds the list view of a run from its row, model name and token total.
def _run_summary(run: Run, model: str, tokens: int) -> RunSummary:
    return RunSummary(
        id=run.id,
        task=run.task,
        status=run.status,
        model=model,
        tokens=tokens,
        started_at=run.started_at,
        finished_at=run.finished_at,
    )


# Builds the list view of an eval from its row and model name.
def _eval_summary(row: Eval, model: str) -> EvalSummary:
    return EvalSummary(
        id=row.id,
        dataset=row.dataset,
        model=model,
        judge_model=row.judge_model,
        case_count=row.case_count,
        passed=row.passed,
        started_at=row.started_at,
        finished_at=row.finished_at,
    )
