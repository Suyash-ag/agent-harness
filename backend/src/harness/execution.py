import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from harness.agents import Agent, agent_for_version
from harness.evals import Case, Score, case_passed, judge_answer, score_case
from harness.failures import Failure, classify
from harness.ollama import OllamaClient
from harness.recorder import (
    CannotResume,
    RunRecorder,
    approved_since_pause,
    load_run,
    run_lock,
)
from harness.runtime import Journal, OllamaRuntime, Pending, RunState, new_run, run

EVAL_MAX_STEPS = 10
EVAL_TIMEOUT_S = 120


# Drives a run to its end and records how it ended: a guard row if a guard stopped it, then the final status.
# With pending or approved it continues an existing run, which only the harness's own loop can do.
async def execute(
    agent: Agent,
    recorder: RunRecorder,
    state: RunState,
    max_steps: int,
    timeout_s: float,
    journal: Journal,
    pending: Pending | None = None,
    resuming: bool = False,
    approved: bool = False,
) -> None:
    try:
        if resuming:
            assert isinstance(agent.runtime, OllamaRuntime)
            await run(
                agent.runtime, state, max_steps, timeout_s, journal, pending, approved
            )
        else:
            await agent.runtime.drive(state, max_steps, timeout_s, journal)
    except Exception as exc:
        await recorder.finish(state, error=f"{type(exc).__name__}: {exc}")
        raise
    if state.stop:
        await recorder.record_stop(state.stop)
    await recorder.finish(state)


# What one eval case produced: the run, its scores and failure label, and any error on the way.
@dataclass
class CaseOutcome:
    run_id: uuid.UUID
    state: RunState
    scores: list[Score]
    passed: bool
    failure: Failure | None
    seconds: float
    error: str | None = None


# Runs one eval case as a normal recorded run, scores it and labels a failure; a crash scores as a failed run.
async def run_case(
    engine: AsyncEngine,
    sessions: async_sessionmaker,
    agent: Agent,
    case: Case,
    judge: OllamaClient | None = None,
) -> CaseOutcome:
    recorder = await RunRecorder.start(
        sessions, agent.version_id, case.input, max_steps=EVAL_MAX_STEPS
    )
    state = new_run(case.input, agent.spec.system_prompt)
    started, errors = time.perf_counter(), []
    try:
        async with run_lock(engine, recorder.run_id):
            await execute(
                agent, recorder, state, EVAL_MAX_STEPS, EVAL_TIMEOUT_S, recorder
            )
    except Exception as exc:  # noqa: BLE001 - one broken case must not stop the eval
        errors.append(f"run: {type(exc).__name__}: {exc}")
    seconds = time.perf_counter() - started
    scores = score_case(case, state)
    if judge:
        try:
            verdict = await judge_answer(judge, case, state)
        except Exception as exc:  # noqa: BLE001 - a judge failure must not count against the agent
            errors.append(f"judge: {type(exc).__name__}: {exc}")
        else:
            scores += [verdict] if verdict else []
    passed = case_passed(scores)
    return CaseOutcome(
        recorder.run_id,
        state,
        scores,
        passed,
        classify(case, state, scores),
        seconds,
        "; ".join(errors) or None,
    )


# Continues a crashed or paused run with the agent version it started with; approve lets waiting calls run.
# A dashboard approval recorded earlier counts as approve. Journal wraps the recorder, e.g. to print events.
async def resume_run(
    engine: AsyncEngine,
    sessions: async_sessionmaker,
    run_id: uuid.UUID,
    approve: bool,
    timeout_s: float,
    ollama_url: str,
    journal: Callable[[RunRecorder], Journal] = lambda recorder: recorder,
    report: Callable[[str], None] = lambda _: None,
) -> RunState:
    async with run_lock(engine, run_id):
        row, state, pending = await load_run(sessions, run_id)
        agent = await agent_for_version(sessions, row.agent_version_id, ollama_url)
        try:
            if agent.spec.runtime != "ollama":
                raise CannotResume(f"{agent.spec.runtime} runs can't be resumed")
            done = sum(len(s.tool_calls) for s in state.steps)
            report(
                f"resume {run_id}: {len(state.steps)} steps and {done} tool calls rebuilt, "
                f"{len(pending.calls) if pending else 0} pending"
            )
            already_approved = await approved_since_pause(sessions, run_id)
            recorder = await RunRecorder.reopen(sessions, run_id)
            if approve and pending and not already_approved:
                names = ", ".join(c["function"]["name"] for _, c in pending.calls)
                await recorder.record_guard("approved", f"human approved: {names}")
            await execute(
                agent,
                recorder,
                state,
                row.max_steps,
                timeout_s,
                journal(recorder),
                pending,
                resuming=True,
                approved=approve or already_approved,
            )
            return state
        finally:
            await agent.close()
