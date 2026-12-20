import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from harness.evals import Case, Score
from harness.runtime import RunState

FailureLabel = Literal[
    "incomplete",
    "loop",
    "wrong_tool",
    "bad_args",
    "hallucinated_success",
    "wrong_output",
]

ADMITS_FAILURE = re.compile(
    r"not found|no such|does ?n[o']t exist|could ?n[o']t|unable|error|fail|invalid|"
    r"isn't|is not|cannot|can't",
    re.IGNORECASE,
)


# Why a case failed, and the agent turn where it went wrong.
@dataclass(frozen=True)
class Failure:
    label: FailureLabel
    step: int
    detail: str


# Every tool call the model asked for, with the turn it asked in; includes calls a guard blocked.
def _requested(state: RunState) -> Iterator[tuple[int, str, dict]]:
    for s in state.steps:
        for c in s.assistant_message.get("tool_calls") or []:
            yield s.number, c["function"]["name"], c["function"]["arguments"]


# The turn the run ended on, or 0 when it ended before the model replied once.
def _last_step(state: RunState) -> int:
    return state.steps[-1].number if state.steps else 0


# Labels a failed case from its trace; checks run in order and the first match wins.
def classify(case: Case, state: RunState, scores: list[Score]) -> Failure | None:
    failed = {s.scorer: s for s in scores if not s.passed and s.scorer != "judge"}
    if not failed:
        return None
    last = _last_step(state)
    if state.status in ("running", "timeout"):
        reason = state.stop.detail if state.stop else "run crashed"
        return Failure("incomplete", last, f"no final answer: {reason}")
    if state.status in ("loop_detected", "max_steps"):
        return Failure("loop", last, state.stop.detail if state.stop else state.status)
    if "tools" in failed or "status" in failed:
        return _wrong_tool(case, state, last)
    if "args" in failed:
        return _bad_args(case, state, last)
    return _wrong_answer(state, failed["output"], last)


# The first unexpected or unknown tool, else the required tool the model never called.
def _wrong_tool(case: Case, state: RunState, last: int) -> Failure:
    expected = set(case.expected_tools or [])
    for s in state.steps:
        for c in s.tool_calls:
            if c.result.error == "unknown_tool":
                return Failure("wrong_tool", s.number, f"called unknown tool {c.name}")
    if case.expected_tools is not None:
        for step, name, _ in _requested(state):
            if name not in expected:
                return Failure("wrong_tool", step, f"called {name}, not expected")
        used = {name for _, name, _ in _requested(state)}
        if missing := sorted(expected - used):
            return Failure("wrong_tool", last, f"never called {', '.join(missing)}")
    if state.status == "waiting_approval":
        return Failure("wrong_tool", last, f"stopped for approval: {state.stop.detail}")
    return Failure(
        "wrong_tool",
        last,
        f"never asked for a tool that needs approval (expected {case.expected_status})",
    )


# The first call rejected by its schema, else the first call to an expected tool with the wrong values.
def _bad_args(case: Case, state: RunState, last: int) -> Failure:
    for s in state.steps:
        for c in s.tool_calls:
            if c.result.error == "invalid_args":
                return Failure("bad_args", s.number, f"{c.name}: {c.result.output}")
    calls = list(_requested(state))
    for e in case.expected_args:
        tried = [(step, args) for step, name, args in calls if name == e.tool]
        if any(all(args.get(k) == v for k, v in e.args.items()) for _, args in tried):
            continue
        if tried:
            step, args = tried[0]
            wrong = {k: args.get(k) for k, v in e.args.items() if args.get(k) != v}
            return Failure("bad_args", step, f"{e.tool} got {wrong}, expected {e.args}")
        return Failure("bad_args", last, f"never called {e.tool} with {e.args}")
    return Failure("bad_args", last, "args scorer failed")


# The tools were right but the answer was not: a success claim over a failed last tool, or a plain wrong answer.
def _wrong_answer(state: RunState, output: Score, last: int) -> Failure:
    tool_calls = [c for s in state.steps for c in s.tool_calls]
    answer = state.final_answer or ""
    if (
        tool_calls
        and not tool_calls[-1].result.ok
        and not ADMITS_FAILURE.search(answer)
    ):
        return Failure(
            "hallucinated_success",
            last,
            f"last tool {tool_calls[-1].name} failed but the answer doesn't say so",
        )
    return Failure("wrong_output", last, output.detail)
