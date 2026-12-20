import hashlib
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from harness.db import AgentVersion, Run, Step
from harness.guards import GuardStop
from harness.registry import ToolResult
from harness.runtime import Pending, RunState, StepResult, ToolCallRecord

RESUMABLE = ("running", "waiting_approval")


# Raised when a run can't be resumed: unknown, already finished, or held by another process.
class CannotResume(Exception):
    pass


# The idempotency key of one tool call: which run, which model reply, which call in that reply.
def tool_key(run_id: uuid.UUID, llm_seq: int, index: int) -> str:
    return f"{run_id}:{llm_seq}:{index}"


# Finds or creates the agent_versions row for this exact config and returns its id.
async def ensure_agent_version(
    sessions: async_sessionmaker, model: str, system_prompt: str, tools: list[dict]
) -> int:
    config = {"model": model, "system_prompt": system_prompt, "tools": tools}
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    async with sessions.begin() as session:
        await session.execute(
            insert(AgentVersion)
            .values(config_hash=config_hash, **config)
            .on_conflict_do_nothing(index_elements=["config_hash"])
        )
        return await session.scalar(
            select(AgentVersion.id).where(AgentVersion.config_hash == config_hash)
        )


# Writes one run to Postgres as it happens: the model reply before its tools run, each tool before and after.
class RunRecorder:
    # Binds the recorder to one run; seq numbers rows in order, llm_seq is the reply the next tool calls belong to.
    def __init__(
        self,
        sessions: async_sessionmaker,
        run_id: uuid.UUID,
        seq: int = 0,
        llm_seq: int = 0,
    ):
        self._sessions = sessions
        self.run_id = run_id
        self._seq = seq
        self._llm_seq = llm_seq
        self._open_tool_id: int | None = None

    # Inserts the runs row with status=running and returns a recorder for it.
    @classmethod
    async def start(
        cls,
        sessions: async_sessionmaker,
        agent_version_id: int,
        task: str,
        max_steps: int,
    ) -> "RunRecorder":
        run = Run(agent_version_id=agent_version_id, task=task, max_steps=max_steps)
        async with sessions.begin() as session:
            session.add(run)
        return cls(sessions, run.id)

    # Marks an existing run as running again and returns a recorder that continues its seq numbers.
    @classmethod
    async def reopen(
        cls, sessions: async_sessionmaker, run_id: uuid.UUID
    ) -> "RunRecorder":
        async with sessions.begin() as session:
            seq = await session.scalar(
                select(func.coalesce(func.max(Step.seq), 0)).where(
                    Step.run_id == run_id
                )
            )
            llm_seq = await session.scalar(
                select(func.coalesce(func.max(Step.seq), 0)).where(
                    Step.run_id == run_id, Step.kind == "llm"
                )
            )
            await session.execute(
                update(Run)
                .where(Run.id == run_id)
                .values(
                    status="running", finished_at=None, error=None, final_answer=None
                )
            )
        return cls(sessions, run_id, seq, llm_seq)

    # Commits the model's reply as an llm row, before any of its tool calls run.
    async def model_replied(self, step: StepResult) -> None:
        row = self._row(
            kind="llm",
            input=None,
            output=step.assistant_message,
            latency_ms=step.latency_ms,
            tokens_in=step.tokens_in,
            tokens_out=step.tokens_out,
        )
        async with self._sessions.begin() as session:
            session.add(row)
        self._llm_seq = row.seq

    # Commits a tool row with output NULL and the call's idempotency key, just before the tool runs.
    async def tool_started(self, index: int, name: str, arguments: dict) -> None:
        row = self._row(
            kind="tool",
            input={
                "name": name,
                "arguments": arguments,
                "key": tool_key(self.run_id, self._llm_seq, index),
            },
            output=None,
            latency_ms=0,
        )
        async with self._sessions.begin() as session:
            session.add(row)
        self._open_tool_id = row.id

    # Fills in the open tool row with the tool's output, error kind and latency.
    async def tool_finished(self, record: ToolCallRecord) -> None:
        async with self._sessions.begin() as session:
            await session.execute(
                update(Step)
                .where(Step.id == self._open_tool_id)
                .values(
                    output={"output": record.result.output},
                    error_kind=record.result.error,
                    latency_ms=record.latency_ms,
                )
            )
        self._open_tool_id = None

    # Commits a guard row: which guard stopped the run and why, or a human approval.
    async def record_guard(self, guard: str, detail: str) -> None:
        row = self._row(
            kind="guard",
            input=None,
            output={"guard": guard, "detail": detail},
            latency_ms=0,
        )
        async with self._sessions.begin() as session:
            session.add(row)

    # Commits the guard row for a GuardStop.
    async def record_stop(self, stop: GuardStop) -> None:
        await self.record_guard(stop.guard, stop.detail)

    # Stamps the final status, answer or error, and finished_at on the runs row.
    async def finish(self, state: RunState, error: str | None = None) -> None:
        async with self._sessions.begin() as session:
            await session.execute(
                update(Run)
                .where(Run.id == self.run_id)
                .values(
                    status="failed" if error else state.status,
                    final_answer=state.final_answer,
                    error=error,
                    finished_at=func.now(),
                )
            )

    # Builds the next Step row for this run with the next seq number.
    def _row(self, **fields) -> Step:
        self._seq += 1
        return Step(run_id=self.run_id, seq=self._seq, **fields)


# Rebuilds a run's state from its rows: history, steps, and the tool calls of the last reply that never finished.
def rebuild(
    task: str, system_prompt: str, rows: list[Step]
) -> tuple[RunState, Pending | None]:
    tool_rows = [r for r in rows if r.kind == "tool"]
    if any("key" not in r.input for r in tool_rows):
        raise CannotResume(
            "run was recorded before tool calls had keys; it can't be resumed"
        )
    done = {r.input["key"]: r for r in tool_rows if r.output is not None}
    started = {r.input["key"] for r in tool_rows if r.output is None}

    state = RunState(
        task=task,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task},
        ],
    )
    pending = None
    for row in (r for r in rows if r.kind == "llm"):
        message = row.output
        state.messages.append(message)
        step = StepResult(
            number=len(state.steps) + 1,
            assistant_message=message,
            latency_ms=row.latency_ms,
            tokens_in=row.tokens_in or 0,
            tokens_out=row.tokens_out or 0,
            tool_calls=[],
            final_answer=None,
        )
        state.steps.append(step)
        calls = message.get("tool_calls") or []
        if not calls:
            step.final_answer = message.get("content", "")
        missing = []
        for index, call in enumerate(calls):
            hit = done.get(tool_key(row.run_id, row.seq, index))
            if hit is None:
                missing.append((index, call))
                continue
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            output = hit.output["output"]
            state.messages.append(
                {"role": "tool", "tool_name": name, "content": output}
            )
            step.tool_calls.append(
                ToolCallRecord(
                    name, arguments, ToolResult(output, hit.error_kind), hit.latency_ms
                )
            )
        pending = (
            Pending(missing, tool_key(row.run_id, row.seq, missing[0][0]) in started)
            if missing
            else None
        )
    return state, pending


# Loads a resumable run: its row, the system prompt it ran with, and its rebuilt state.
async def load_run(
    sessions: async_sessionmaker, run_id: uuid.UUID
) -> tuple[Run, RunState, Pending | None]:
    async with sessions() as session:
        run = await session.get(Run, run_id)
        if run is None:
            raise CannotResume(f"no run {run_id}")
        if run.status not in RESUMABLE:
            raise CannotResume(
                f"run is {run.status}; only {', '.join(RESUMABLE)} runs resume"
            )
        prompt = await session.scalar(
            select(AgentVersion.system_prompt).where(
                AgentVersion.id == run.agent_version_id
            )
        )
        rows = (
            await session.scalars(
                select(Step).where(Step.run_id == run_id).order_by(Step.seq)
            )
        ).all()
    state, pending = rebuild(run.task, prompt, list(rows))
    return run, state, pending


# Holds a Postgres advisory lock on the run, so only one process drives it; a killed process releases it.
@asynccontextmanager
async def run_lock(engine: AsyncEngine, run_id: uuid.UUID) -> AsyncIterator[None]:
    key = {"id": str(run_id)}
    async with engine.connect() as conn:
        got = await conn.scalar(
            text("SELECT pg_try_advisory_lock(hashtextextended(:id, 0))"), key
        )
        if not got:
            raise CannotResume(f"run {run_id} is being driven by another process")
        try:
            yield
        finally:
            await conn.execute(
                text("SELECT pg_advisory_unlock(hashtextextended(:id, 0))"), key
            )
