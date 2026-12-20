import argparse
import asyncio
import json
import os

from harness.db import make_sessions
from harness.ollama import OllamaClient
from harness.recorder import RunRecorder, ensure_agent_version
from harness.runtime import SYSTEM_PROMPT, OllamaRuntime, StepResult, new_run, run
from harness.tools import default_registry


# Prints one step: model latency and tokens, each tool call with its result, and the final answer.
def print_step(step: StepResult) -> None:
    print(
        f"── step {step.number} · llm {step.latency_ms}ms · tokens {step.tokens_in}→{step.tokens_out}"
    )
    for call in step.tool_calls:
        print(f"   → {call.name}({json.dumps(call.arguments)})")
        if call.result.ok:
            print(f"   ← {call.result.output}")
        else:
            print(f"   ✗ [{call.result.error}] {call.result.output}")
    if step.final_answer is not None:
        print(f"   final: {step.final_answer}")
    if step.stop is not None:
        print(f"   ⛔ {step.stop.guard}: {step.stop.detail}")


# Runs one task end to end, recording every step to Postgres, and prints the totals.
async def run_task(task: str, max_steps: int, timeout_s: float) -> None:
    model = os.environ.get("MODEL", "qwen2.5:7b")
    registry = default_registry()
    client = OllamaClient(
        base_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"), model=model
    )
    engine, sessions = make_sessions()
    try:
        version_id = await ensure_agent_version(
            sessions, model, SYSTEM_PROMPT, registry.schemas()
        )
        recorder = await RunRecorder.start(sessions, version_id, task, max_steps)
        print(f"run {recorder.run_id}")

        # Prints the step, then commits it so it survives a crash.
        async def on_step(step: StepResult) -> None:
            print_step(step)
            await recorder.record_step(step)

        state = new_run(task)
        try:
            await run(
                OllamaRuntime(client, registry), state, max_steps, timeout_s, on_step
            )
        except Exception as exc:
            await recorder.finish(state, error=f"{type(exc).__name__}: {exc}")
            raise
        if state.stop and state.stop.guard in ("max_steps", "timeout"):
            print(f"   ⛔ {state.stop.guard}: {state.stop.detail}")
        if state.stop:
            await recorder.record_guard(state.stop)
        await recorder.finish(state)
    finally:
        await client.aclose()
        await engine.dispose()

    tokens = sum(s.tokens_in + s.tokens_out for s in state.steps)
    latency = sum(s.latency_ms for s in state.steps)
    print(
        f"\nstatus={state.status} steps={len(state.steps)} tokens={tokens} llm_time={latency}ms"
    )


# CLI entry point: `harness run "<task>" [--max-steps N]`.
def main() -> None:
    parser = argparse.ArgumentParser(prog="harness")
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="run the agent on one task")
    run_cmd.add_argument("task")
    run_cmd.add_argument("--max-steps", type=int, default=10)
    run_cmd.add_argument("--timeout", type=float, default=300, help="seconds per run")
    args = parser.parse_args()
    asyncio.run(run_task(args.task, args.max_steps, args.timeout))


if __name__ == "__main__":
    main()
