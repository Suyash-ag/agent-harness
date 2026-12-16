import argparse
import asyncio
import json
import os

from harness.ollama import OllamaClient
from harness.runtime import OllamaRuntime, StepResult, new_run, run


def print_step(step: StepResult) -> None:
    print(
        f"── step {step.number} · llm {step.latency_ms}ms · tokens {step.tokens_in}→{step.tokens_out}"
    )
    for call in step.tool_calls:
        marker = "←" if call.result.ok else "✗"
        print(f"   → {call.name}({json.dumps(call.arguments)})")
        print(f"   {marker} {call.result.output}")
    if step.final_answer is not None:
        print(f"   final: {step.final_answer}")


async def run_task(task: str, max_steps: int) -> None:
    client = OllamaClient(
        base_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
        model=os.environ.get("MODEL", "qwen2.5:7b"),
    )
    try:
        state = await run(OllamaRuntime(client), new_run(task), max_steps, print_step)
    finally:
        await client.aclose()

    tokens = sum(s.tokens_in + s.tokens_out for s in state.steps)
    latency = sum(s.latency_ms for s in state.steps)
    print(
        f"\nstatus={state.status} steps={len(state.steps)} tokens={tokens} llm_time={latency}ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="harness")
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="run the agent on one task")
    run_cmd.add_argument("task")
    run_cmd.add_argument("--max-steps", type=int, default=10)
    args = parser.parse_args()
    asyncio.run(run_task(args.task, args.max_steps))


if __name__ == "__main__":
    main()
