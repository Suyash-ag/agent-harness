import argparse
import asyncio
import json
import os
import uuid
from collections import Counter

from harness.agents import AgentSpec, BadAgentSpec, prepare_agent
from harness.compare import compare
from harness.db import make_sessions
from harness.evals import Score, case_passed, load_dataset
from harness.execution import execute, resume_run, run_case
from harness.failures import Failure
from harness.ollama import OllamaClient
from harness.queue import enqueue_benchmark, work
from harness.recorder import CannotResume, EvalRecorder, RunRecorder, run_lock
from harness.runtime import RunState, StepResult, ToolCallRecord, new_run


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


DEFAULT_AGENT = os.environ.get("MODEL", "qwen2.5:7b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


# Prints how a run ended and its totals.
def _print_end(state: RunState) -> None:
    if state.final_answer is not None:
        print(f"   final: {state.final_answer}")
    if state.stop:
        print(f"   ⛔ {state.stop.guard}: {state.stop.detail}")
    tokens = sum(s.tokens_in + s.tokens_out for s in state.steps)
    latency = sum(s.latency_ms for s in state.steps)
    print(
        f"\nstatus={state.status} steps={len(state.steps)} tokens={tokens} llm_time={latency}ms"
    )


# Starts a new run of one task with one agent, printing and recording every event as it happens.
async def run_task(
    task: str, agent_spec: str, max_steps: int, timeout_s: float
) -> None:
    engine, sessions = make_sessions()
    agent = None
    try:
        agent = await prepare_agent(sessions, AgentSpec.parse(agent_spec), OLLAMA_URL)
        recorder = await RunRecorder.start(sessions, agent.version_id, task, max_steps)
        print(f"run {recorder.run_id} · {agent.spec}")
        state = new_run(task, agent.spec.system_prompt)
        async with run_lock(engine, recorder.run_id):
            await execute(
                agent, recorder, state, max_steps, timeout_s, PrintingJournal(recorder)
            )
        _print_end(state)
    finally:
        if agent:
            await agent.close()
        await engine.dispose()


# Continues a crashed or paused run with the agent it started with; approve lets the calls it waits on run.
async def resume_task(run_id: uuid.UUID, approve: bool, timeout_s: float) -> None:
    engine, sessions = make_sessions()
    try:
        state = await resume_run(
            engine,
            sessions,
            run_id,
            approve,
            timeout_s,
            OLLAMA_URL,
            journal=PrintingJournal,
            report=print,
        )
        _print_end(state)
    finally:
        await engine.dispose()


# Prints pass rate, each scorer's pass rate, mean tool precision/recall, and how many failures got each label.
def _print_summary(
    results: list[list[Score]], failures: list[Failure], tokens: int, seconds: float
) -> None:
    passed = sum(case_passed(scores) for scores in results)
    print(f"\npass rate  {passed}/{len(results)}  ({passed / len(results):.0%})")
    for name in ("status", "tools", "args", "output", "judge"):
        scores = [s for case in results for s in case if s.scorer == name]
        if not scores:
            continue
        line = f"  {name:<8} {sum(s.passed for s in scores)}/{len(scores)}"
        if name == "judge":
            line += "   (advisory, not in pass rate)"
        if name == "tools":
            p = sum(s.metrics["precision"] for s in scores) / len(scores)
            r = sum(s.metrics["recall"] for s in scores) / len(scores)
            line += f"   precision {p:.2f}  recall {r:.2f}"
        print(line)
    pairs = [
        (by["output"].passed, by["judge"].passed)
        for by in ({s.scorer: s for s in case} for case in results)
        if "output" in by and "judge" in by
    ]
    if pairs:
        agree = sum(o == j for o, j in pairs)
        print(f"  judge agrees with output rules on {agree}/{len(pairs)} cases")
    if failures:
        counts = Counter(f.label for f in failures).most_common()
        print("  failures " + "  ".join(f"{label} {n}" for label, n in counts))
    print(f"  tokens {tokens}  time {seconds:.0f}s")


# Runs every case of a dataset against one agent in order, prints a line per case, and saves the results.
async def eval_dataset(
    dataset: str, agent_spec: str, only: list[str] | None, judge_model: str | None
) -> None:
    cases = [c for c in load_dataset(dataset) if not only or c.id in only]
    engine, sessions = make_sessions()
    agent = judge = None
    try:
        agent = await prepare_agent(sessions, AgentSpec.parse(agent_spec), OLLAMA_URL)
        if judge_model:
            judge = OllamaClient(base_url=OLLAMA_URL, model=judge_model)
        print(
            f"eval {dataset} · {agent.spec} · judge {judge_model or 'off'} · {len(cases)} cases"
        )
        recorder = await EvalRecorder.start(
            sessions, dataset, agent.version_id, len(cases), judge_model
        )
        print(f"eval id {recorder.eval_id}\n")
        results, failures, tokens, total = [], [], 0, 0.0
        for case in cases:
            outcome = await run_case(engine, sessions, agent, case, judge)
            used = sum(s.tokens_in + s.tokens_out for s in outcome.state.steps)
            tokens, total = tokens + used, total + outcome.seconds
            print(
                f"{'✓' if outcome.passed else '✗'} {case.id:<28} {outcome.state.status:<17} {used:>5} tok {outcome.seconds:>5.1f}s  run {str(outcome.run_id)[:8]}"
            )
            if outcome.error:
                print(f"     error: {outcome.error}")
            for s in outcome.scores:
                if not s.passed:
                    print(f"     {s.scorer}: {s.detail}")
            if outcome.failure:
                f = outcome.failure
                print(f"     → {f.label} at step {f.step}: {f.detail}")
                failures.append(f)
            await recorder.record_case(
                case.id, outcome.run_id, outcome.passed, outcome.scores, outcome.failure
            )
            results.append(outcome.scores)
        await recorder.finish(sum(case_passed(s) for s in results))
        _print_summary(results, failures, tokens, total)
    finally:
        for closer in (agent and agent.close, judge and judge.aclose):
            if closer:
                await closer()
        await engine.dispose()


# Queues a dataset against several agents, then (unless enqueue_only) works the queue and prints the comparison.
async def bench(
    dataset: str, agent_specs: list[str], concurrency: int, enqueue_only: bool
) -> None:
    specs = [AgentSpec.parse(a) for a in agent_specs]
    cases = load_dataset(dataset)
    engine, sessions = make_sessions()
    try:
        version_ids = []
        for spec in specs:
            agent = await prepare_agent(sessions, spec, OLLAMA_URL)
            version_ids.append(agent.version_id)
            await agent.close()
        benchmark_id = await enqueue_benchmark(sessions, dataset, version_ids, cases)
        print(
            f"benchmark {benchmark_id}: {len(specs)} agents × {len(cases)} cases queued"
        )
        if enqueue_only:
            return
        await work(engine, sessions, OLLAMA_URL, concurrency, exit_when_idle=True)
        _print_comparison(await compare(sessions, benchmark_id))
    finally:
        await engine.dispose()


# Prints one row per agent version: pass rate, averages per case, and the failure-label mix.
def _print_comparison(rows) -> None:
    print(
        f"\n{'agent':<30} {'passed':>9} {'turns':>6} {'secs':>6} {'tokens':>7}  failures"
    )
    for r in rows:
        mix = "  ".join(f"{k} {v}" for k, v in sorted(r.labels.items()))
        avg = lambda x, fmt: "—" if x is None else format(x, fmt)
        print(
            f"{r.agent:<30} {r.passed:>3}/{r.cases:<3} {r.passed / r.cases:>4.0%}"
            f" {avg(r.avg_turns, '.1f'):>6} {avg(r.avg_seconds, '.1f'):>6}"
            f" {avg(r.avg_tokens, '.0f'):>7}  {mix}"
        )


# Works the queue until stopped: what the docker worker service runs.
async def worker(concurrency: int) -> None:
    engine, sessions = make_sessions()
    try:
        print(f"worker · {concurrency} at a time · ollama {OLLAMA_URL}")
        await work(engine, sessions, OLLAMA_URL, concurrency, exit_when_idle=False)
    finally:
        await engine.dispose()


# CLI entry point: run, resume, eval, bench and worker.
def main() -> None:
    parser = argparse.ArgumentParser(prog="harness")
    commands = parser.add_subparsers(dest="command", required=True)
    agent_help = "[runtime/]model[@prompt], e.g. langgraph/qwen2.5:7b@careful"

    run_cmd = commands.add_parser("run", help="run the agent on one task")
    run_cmd.add_argument("task")
    run_cmd.add_argument("--agent", default=DEFAULT_AGENT, help=agent_help)
    run_cmd.add_argument("--max-steps", type=int, default=10)
    run_cmd.add_argument("--timeout", type=float, default=300, help="seconds per run")

    resume_cmd = commands.add_parser("resume", help="continue a crashed or paused run")
    resume_cmd.add_argument("run_id", type=uuid.UUID)
    resume_cmd.add_argument(
        "--approve", action="store_true", help="let the tool calls it waits on run"
    )
    resume_cmd.add_argument("--timeout", type=float, default=300)

    eval_cmd = commands.add_parser("eval", help="score one agent on a dataset")
    eval_cmd.add_argument("--dataset", default="github_v1")
    eval_cmd.add_argument("--agent", default=DEFAULT_AGENT, help=agent_help)
    eval_cmd.add_argument(
        "--case", action="append", help="run only this case id (repeatable)"
    )
    eval_cmd.add_argument(
        "--judge", metavar="MODEL", help="also grade answers with this local model"
    )

    bench_cmd = commands.add_parser("bench", help="compare agents on one dataset")
    bench_cmd.add_argument("--dataset", default="github_v1")
    bench_cmd.add_argument(
        "--agent", action="append", required=True, help=agent_help + " (repeatable)"
    )
    bench_cmd.add_argument("--concurrency", type=int, default=2)
    bench_cmd.add_argument(
        "--enqueue-only", action="store_true", help="queue it for a running worker"
    )

    worker_cmd = commands.add_parser("worker", help="run queued jobs until stopped")
    worker_cmd.add_argument("--concurrency", type=int, default=2)

    args = parser.parse_args()
    try:
        if args.command == "run":
            coro = run_task(args.task, args.agent, args.max_steps, args.timeout)
        elif args.command == "resume":
            coro = resume_task(args.run_id, args.approve, args.timeout)
        elif args.command == "eval":
            coro = eval_dataset(args.dataset, args.agent, args.case, args.judge)
        elif args.command == "bench":
            coro = bench(args.dataset, args.agent, args.concurrency, args.enqueue_only)
        else:
            coro = worker(args.concurrency)
        asyncio.run(coro)
    except CannotResume as exc:
        parser.exit(1, f"cannot resume: {exc}\n")
    except BadAgentSpec as exc:
        parser.exit(2, f"bad --agent: {exc}\n")


if __name__ == "__main__":
    main()
