import argparse
import asyncio
import json
import os
import time
import uuid
from collections import Counter

from harness.db import make_sessions
from harness.evals import (
    Case,
    Score,
    case_passed,
    judge_answer,
    load_dataset,
    score_case,
)
from harness.failures import Failure, classify
from harness.ollama import OllamaClient
from harness.recorder import (
    CannotResume,
    EvalRecorder,
    RunRecorder,
    approved_since_pause,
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


DEFAULT_MODEL = os.environ.get("MODEL", "qwen2.5:7b")
EVAL_MAX_STEPS = 10
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


# Builds the model client and registry, and the agent_versions id for this exact config.
async def _agent(
    sessions, model: str = DEFAULT_MODEL
) -> tuple[OllamaClient, OllamaRuntime, int]:
    registry = default_registry()
    client = OllamaClient(base_url=OLLAMA_URL, model=model)
    version_id = await ensure_agent_version(
        sessions, model, SYSTEM_PROMPT, registry.schemas()
    )
    return client, OllamaRuntime(client, registry), version_id


# Runs the loop to an end and records how it ended: guard row if a guard stopped it, then the final status.
async def _execute(
    runtime: OllamaRuntime,
    recorder: RunRecorder,
    state: RunState,
    max_steps: int,
    timeout_s: float,
    journal,
    pending: Pending | None = None,
    approved: bool = False,
) -> None:
    try:
        await run(runtime, state, max_steps, timeout_s, journal, pending, approved)
    except Exception as exc:
        await recorder.finish(state, error=f"{type(exc).__name__}: {exc}")
        raise
    if state.stop:
        await recorder.record_stop(state.stop)
    await recorder.finish(state)


# Executes the run while printing every event, then prints how it ended and the totals.
async def _drive(
    runtime: OllamaRuntime,
    recorder: RunRecorder,
    state: RunState,
    max_steps: int,
    timeout_s: float,
    pending: Pending | None = None,
    approved: bool = False,
) -> None:
    await _execute(
        runtime,
        recorder,
        state,
        max_steps,
        timeout_s,
        PrintingJournal(recorder),
        pending,
        approved,
    )
    if state.final_answer is not None:
        print(f"   final: {state.final_answer}")
    if state.stop:
        print(f"   ⛔ {state.stop.guard}: {state.stop.detail}")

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
            already_approved = await approved_since_pause(sessions, run_id)
            recorder = await RunRecorder.reopen(sessions, run_id)
            if approve and pending and not already_approved:
                names = ", ".join(c["function"]["name"] for _, c in pending.calls)
                await recorder.record_guard("approved", f"human approved: {names}")
            await _drive(
                runtime,
                recorder,
                state,
                row.max_steps,
                timeout_s,
                pending,
                approve or already_approved,
            )
    finally:
        if client:
            await client.aclose()
        await engine.dispose()


# Runs one eval case as a normal recorded run and scores it; a crash scores as a failed run.
async def _eval_case(
    engine,
    sessions,
    runtime: OllamaRuntime,
    version_id: int,
    case: Case,
    judge: OllamaClient | None,
) -> tuple[RunState, list[Score], uuid.UUID, float]:
    recorder = await RunRecorder.start(
        sessions, version_id, case.input, max_steps=EVAL_MAX_STEPS
    )
    state = new_run(case.input)
    started = time.perf_counter()
    try:
        async with run_lock(engine, recorder.run_id):
            await _execute(runtime, recorder, state, EVAL_MAX_STEPS, 120, recorder)
    except Exception as exc:  # noqa: BLE001 - one broken case must not stop the eval
        print(f"   error in {case.id}: {type(exc).__name__}: {exc}")
    seconds = time.perf_counter() - started
    scores = score_case(case, state)
    if judge:
        try:
            verdict = await judge_answer(judge, case, state)
        except Exception as exc:  # noqa: BLE001 - a judge failure must not count against the agent
            print(f"   judge error in {case.id}: {type(exc).__name__}: {exc}")
        else:
            scores += [verdict] if verdict else []
    return state, scores, recorder.run_id, seconds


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


# Runs every case of a dataset against one model, prints a line per case and the scores.
async def eval_dataset(
    dataset: str, model: str, only: list[str] | None, judge_model: str | None
) -> None:
    cases = [c for c in load_dataset(dataset) if not only or c.id in only]
    engine, sessions = make_sessions()
    client = judge = None
    try:
        client, runtime, version_id = await _agent(sessions, model)
        if judge_model:
            judge = OllamaClient(base_url=OLLAMA_URL, model=judge_model)
        print(
            f"eval {dataset} · {model} · judge {judge_model or 'off'} · {len(cases)} cases"
        )
        recorder = await EvalRecorder.start(
            sessions, dataset, version_id, len(cases), judge_model
        )
        print(f"eval id {recorder.eval_id}\n")
        results, failures, tokens, total = [], [], 0, 0.0
        for case in cases:
            state, scores, run_id, seconds = await _eval_case(
                engine, sessions, runtime, version_id, case, judge
            )
            ok = case_passed(scores)
            used = sum(s.tokens_in + s.tokens_out for s in state.steps)
            tokens, total = tokens + used, total + seconds
            print(
                f"{'✓' if ok else '✗'} {case.id:<28} {state.status:<17} {used:>5} tok {seconds:>5.1f}s  run {str(run_id)[:8]}"
            )
            for s in scores:
                if not s.passed:
                    print(f"     {s.scorer}: {s.detail}")
            failure = classify(case, state, scores)
            if failure:
                print(
                    f"     → {failure.label} at step {failure.step}: {failure.detail}"
                )
                failures.append(failure)
            await recorder.record_case(case.id, run_id, ok, scores, failure)
            results.append(scores)
        await recorder.finish(sum(case_passed(s) for s in results))
        _print_summary(results, failures, tokens, total)
    finally:
        for c in (client, judge):
            if c:
                await c.aclose()
        await engine.dispose()


# CLI entry point: `harness run "<task>"`, `harness resume <run_id> [--approve]`, `harness eval --dataset <name>`.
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
    eval_cmd = commands.add_parser("eval", help="score the agent on a dataset")
    eval_cmd.add_argument("--dataset", default="github_v1")
    eval_cmd.add_argument("--model", default=DEFAULT_MODEL)
    eval_cmd.add_argument(
        "--case", action="append", help="run only this case id (repeatable)"
    )
    eval_cmd.add_argument(
        "--judge", metavar="MODEL", help="also grade answers with this local model"
    )
    args = parser.parse_args()
    try:
        if args.command == "run":
            asyncio.run(run_task(args.task, args.max_steps, args.timeout))
        elif args.command == "eval":
            asyncio.run(eval_dataset(args.dataset, args.model, args.case, args.judge))
        else:
            asyncio.run(resume_task(args.run_id, args.approve, args.timeout))
    except CannotResume as exc:
        parser.exit(1, f"cannot resume: {exc}\n")


if __name__ == "__main__":
    main()
