import hashlib
import json
import uuid

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import async_sessionmaker

from harness.db import AgentVersion, Run, Step
from harness.guards import GuardStop
from harness.runtime import RunState, StepResult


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


# Writes one run to Postgres as it happens: each step is committed the moment it finishes.
class RunRecorder:
    # Binds the recorder to one run; seq numbers every row of that run in order.
    def __init__(self, sessions: async_sessionmaker, run_id: uuid.UUID):
        self._sessions = sessions
        self.run_id = run_id
        self._seq = 0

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

    # Commits one llm row plus one row per tool call, in a single transaction.
    async def record_step(self, step: StepResult) -> None:
        rows = [
            self._row(
                kind="llm",
                input=None,
                output=step.assistant_message,
                latency_ms=step.latency_ms,
                tokens_in=step.tokens_in,
                tokens_out=step.tokens_out,
            )
        ]
        for call in step.tool_calls:
            rows.append(
                self._row(
                    kind="tool",
                    input={"name": call.name, "arguments": call.arguments},
                    output={"output": call.result.output},
                    error_kind=call.result.error,
                    latency_ms=call.latency_ms,
                )
            )
        async with self._sessions.begin() as session:
            session.add_all(rows)

    # Commits a guard row saying which guard stopped the run and why.
    async def record_guard(self, stop: GuardStop) -> None:
        row = self._row(
            kind="guard",
            input=None,
            output={"guard": stop.guard, "detail": stop.detail},
            latency_ms=0,
        )
        async with self._sessions.begin() as session:
            session.add(row)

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
