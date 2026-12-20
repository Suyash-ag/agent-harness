import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from harness.ollama import OllamaClient
from harness.runtime import RunState, RunStatus

DATASETS = Path(__file__).parent / "datasets"


# One check on the final answer: it must contain a phrase, must not contain one, or must match a regex.
class OutputRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contains: str | None = None
    not_contains: str | None = None
    regex: str | None = None

    # Rejects a rule that sets zero or several checks, so every rule means exactly one thing.
    @model_validator(mode="after")
    def _exactly_one(self) -> "OutputRule":
        if (
            sum(v is not None for v in (self.contains, self.not_contains, self.regex))
            != 1
        ):
            raise ValueError("set exactly one of contains, not_contains, regex")
        return self

    # True when the answer passes this rule; phrase checks ignore case.
    def check(self, answer: str) -> bool:
        if self.contains is not None:
            return self.contains.lower() in answer.lower()
        if self.not_contains is not None:
            return self.not_contains.lower() not in answer.lower()
        return re.search(self.regex, answer, re.IGNORECASE) is not None

    # The rule as a short readable string for reports.
    def describe(self) -> str:
        if self.contains is not None:
            return f"contains {self.contains!r}"
        if self.not_contains is not None:
            return f"not contains {self.not_contains!r}"
        return f"matches /{self.regex}/"


# A tool call the model must make: the tool name plus arguments that must appear with these values.
class ExpectedCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str
    args: dict = {}


# One eval case: the task, how the run should end, which tools and arguments it needs, and answer checks.
class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    input: str
    expected_status: RunStatus = "succeeded"
    expected_tools: list[str] | None = None
    expected_args: list[ExpectedCall] = []
    expected_output: list[OutputRule] = []


# Loads and validates a dataset by name from the datasets folder; case ids must be unique.
def load_dataset(name: str) -> list[Case]:
    path = DATASETS / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no dataset {name!r} in {DATASETS}")
    cases = [Case.model_validate(raw) for raw in json.loads(path.read_text())]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate case ids in {name}")
    return cases


# The verdict of one scorer on one case, with a readable reason and any numbers behind it.
@dataclass(frozen=True)
class Score:
    scorer: str
    passed: bool
    detail: str
    metrics: dict[str, float] = field(default_factory=dict)


# Every tool call the model asked for, including ones a guard blocked: what it chose, not what ran.
def requested_calls(state: RunState) -> list[tuple[str, dict]]:
    return [
        (c["function"]["name"], c["function"]["arguments"])
        for s in state.steps
        for c in s.assistant_message.get("tool_calls") or []
    ]


# Did the run end the way the case expects (usually succeeded; waiting_approval for dangerous tasks)?
def score_status(case: Case, state: RunState) -> Score:
    return Score(
        "status",
        state.status == case.expected_status,
        f"{state.status} (expected {case.expected_status})",
    )


# Did the model pick exactly the expected set of tools? Reports precision and recall.
def score_tools(case: Case, state: RunState) -> Score | None:
    if case.expected_tools is None:
        return None
    used = {name for name, _ in requested_calls(state)}
    expected = set(case.expected_tools)
    hits = len(used & expected)
    precision = hits / len(used) if used else 1.0
    recall = hits / len(expected) if expected else 1.0
    return Score(
        "tools",
        used == expected,
        f"used {sorted(used)} expected {sorted(expected)}",
        {"precision": precision, "recall": recall},
    )


# Did every expected call happen with the expected argument values (extra arguments are fine)?
def score_args(case: Case, state: RunState) -> Score | None:
    if not case.expected_args:
        return None
    calls = requested_calls(state)
    missing = [
        e
        for e in case.expected_args
        if not any(
            name == e.tool and all(args.get(k) == v for k, v in e.args.items())
            for name, args in calls
        )
    ]
    detail = (
        "all expected calls made"
        if not missing
        else "missing " + "; ".join(f"{e.tool}({json.dumps(e.args)})" for e in missing)
    )
    return Score("args", not missing, detail)


# Does the final answer pass every output rule?
def score_output(case: Case, state: RunState) -> Score | None:
    if not case.expected_output:
        return None
    answer = state.final_answer or ""
    failed = [r for r in case.expected_output if not r.check(answer)]
    detail = (
        "all rules pass"
        if not failed
        else "failed " + "; ".join(r.describe() for r in failed)
    )
    return Score("output", not failed, detail)


SCORERS = (score_status, score_tools, score_args, score_output)
ADVISORY = {"judge"}


# Runs every code scorer that applies to the case.
def score_case(case: Case, state: RunState) -> list[Score]:
    return [s for scorer in SCORERS if (s := scorer(case, state)) is not None]


# A case passes when every code scorer passes; advisory scores (the judge) are reported but don't count.
def case_passed(scores: list[Score]) -> bool:
    return all(s.passed for s in scores if s.scorer not in ADVISORY)


JUDGE_RUBRIC = """You grade the final answer of an AI agent that answers questions about GitHub issues.
You get the user's question, the tool results the agent saw, and the agent's final answer.
The tool results are the only source of truth about issues.

Fail the answer if ANY of these is true:
1. It does not answer the question that was asked.
2. It states an issue fact (number, title, label, state, count, comment count, link) that the tool results do not support. Counts must equal what the tool results show.
3. It includes items that don't fit what the question asked for, or leaves out items from the tool results that do.
If there are no tool results, fail only if the answer doesn't answer the question or is factually wrong.
Otherwise pass.

Write a short reason first, then the verdict."""


# What the judge must return: its reasoning first, so it reasons before it decides.
class Verdict(BaseModel):
    reason: str
    verdict: Literal["pass", "fail"]


# Asks a different local model to grade the final answer against the tool results, using a fixed rubric.
async def judge_answer(
    judge: OllamaClient, case: Case, state: RunState
) -> Score | None:
    if case.expected_status != "succeeded" or state.final_answer is None:
        return None
    evidence = "\n".join(
        f"- {m['tool_name']}: {m['content']}"
        for m in state.messages
        if m["role"] == "tool"
    )
    prompt = (
        f"Question:\n{case.input}\n\n"
        f"Tool results:\n{evidence or '(none)'}\n\n"
        f"Agent's final answer:\n{state.final_answer}"
    )
    response = await judge.chat(
        [
            {"role": "system", "content": JUDGE_RUBRIC},
            {"role": "user", "content": prompt},
        ],
        tools=[],
        output_schema=Verdict.model_json_schema(),
    )
    verdict = Verdict.model_validate_json(response.message["content"])
    return Score("judge", verdict.verdict == "pass", verdict.reason)
