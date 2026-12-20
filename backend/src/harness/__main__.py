import argparse
import asyncio
import json
import os
import uuid

from harness.db import make_sessions
from harness.ollama import OllamaClient
from harness.recorder import (
    CannotResume,
    RunRecorder,
    ensure_agent_version,
    load_run,
    run_lock,
)
from harness.runtime import (
    SYSTEM_PROMPT,
    OllamaRuntime,
    Pending,
    RunState,
    StepResult,
    ToolCallRecord,
    new_run,
    run,
)
from harness.tools import default_registry


# Prints each event as it happens and passes it to the recorder, which commits it.
class PrintingJournal:
    # Wraps the recorder that does the durable writes.
    def __init__(self, recorder: RunRecorder):
        self._recorder = recorder

    # Prints the step header and commits the model's reply.
    async def model_replied(self, step: StepResult) -> None:
        print(
            f"── step {step.number} · llm {step.latency_ms}ms · tokens {step.tokens_in}→{step.tokens_out}"
        )
        await self._recorder.model_replied(step)

    # Prints the call and commits the started tool row.
    async def tool_started(self, index: int, name: str, arguments: dict) -> None:
        print(f"   → {name}({json.dumps(arguments)})")
        await self._recorder.tool_started(index, name, arguments)

    # Prints the result and commits it.
    async def tool_finished(self, record: ToolCallRecord) -> None:
        if record.result.ok:
            print(f"   ← {record.result.output}")
        else:
            print(f"   ✗ [{record.result.error}] {record.result.output}")
        await self._recorder.tool_finished(record)


# Builds the model client and registry from env, and the agent_versions id for this exact config.
async def _agent(sessions) -> tuple[OllamaClient, OllamaRuntime, int]:
    model = os.environ.get("MODEL", "qwen2.5:7b")
    registry = default_registry()
    client = OllamaClient(
        base_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"), model=model
    )
    version_id = await ensure_agent_version(
        sessions, model, SYSTEM_PROMPT, registry.schemas()
    )
    return client, OllamaRuntime(client, registry), version_id


# Drives the loop to an end, records how it ended, and prints the totals.
async def _drive(
    runtime: OllamaRuntime,
    recorder: RunRecorder,
    state: RunState,
    max_steps: int,
    timeout_s: float,
    pending: Pending | None = None,
    approved: bool = False,
) -> None:
    try:
        await run(
            runtime,
            state,
            max_steps,
            timeout_s,
            PrintingJournal(recorder),
            pending,
            approved,
        )
    except Exception as exc:
        await recorder.finish(state, error=f"{type(exc).__name__}: {exc}")
        raise
    if state.final_answer is not None:
        print(f"   final: {state.final_answer}")
    if state.stop:
        print(f"   ⛔ {state.stop.guard}: {state.stop.detail}")
        await recorder.record_stop(state.stop)
    await recorder.finish(state)

    tokens = sum(s.tokens_in + s.tokens_out for s in state.steps)
    latency = sum(s.latency_ms for s in state.steps)
    print(
        f"\nstatus={state.status} steps={len(state.steps)} tokens={tokens} llm_time={latency}ms"
    )


# Starts a new run of one task, recording every event to Postgres as it happens.
async def run_task(task: str, max_steps: int, timeout_s: float) -> None:
    engine, sessions = make_sessions()
    client = None
    try:
        client, runtime, version_id = await _agent(sessions)
        recorder = await RunRecorder.start(sessions, version_id, task, max_steps)
        print(f"run {recorder.run_id}")
        async with run_lock(engine, recorder.run_id):
            await _drive(runtime, recorder, new_run(task), max_steps, timeout_s)
    finally:
        if client:
            await client.aclose()
        await engine.dispose()


# Continues a crashed or paused run from its rows; approve lets the calls it is waiting on run.
async def resume_task(run_id: uuid.UUID, approve: bool, timeout_s: float) -> None:
    engine, sessions = make_sessions()
    client = None
    try:
        client, runtime, version_id = await _agent(sessions)
        async with run_lock(engine, run_id):
            row, state, pending = await load_run(sessions, run_id)
            if row.agent_version_id != version_id:
                raise CannotResume(
                    "model, prompt or tools changed since this run started"
                )
            done = sum(len(s.tool_calls) for s in state.steps)
            print(
                f"resume {run_id}: {len(state.steps)} steps and {done} tool calls rebuilt, "
                f"{len(pending.calls) if pending else 0} pending"
            )
            recorder = await RunRecorder.reopen(sessions, run_id)
            if approve and pending:
                names = ", ".join(c["function"]["name"] for _, c in pending.calls)
                await recorder.record_guard("approved", f"human approved: {names}")
            await _drive(
                runtime, recorder, state, row.max_steps, timeout_s, pending, approve
            )
    finally:
        if client:
            await client.aclose()
        await engine.dispose()


# CLI entry point: `harness run "<task>"` and `harness resume <run_id> [--approve]`.
def main() -> None:
    parser = argparse.ArgumentParser(prog="harness")
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="run the agent on one task")
    run_cmd.add_argument("task")
    run_cmd.add_argument("--max-steps", type=int, default=10)
    run_cmd.add_argument("--timeout", type=float, default=300, help="seconds per run")
    resume_cmd = commands.add_parser("resume", help="continue a crashed or paused run")
    resume_cmd.add_argument("run_id", type=uuid.UUID)
    resume_cmd.add_argument(
        "--approve", action="store_true", help="let the tool calls it waits on run"
    )
    resume_cmd.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    try:
        if args.command == "run":
            asyncio.run(run_task(args.task, args.max_steps, args.timeout))
        else:
            asyncio.run(resume_task(args.run_id, args.approve, args.timeout))
    except CannotResume as exc:
        parser.exit(1, f"cannot resume: {exc}\n")


if __name__ == "__main__":
    main()
