import asyncio

import pytest
from pydantic import ValidationError

from harness.evals import Case, OutputRule, judge_answer, load_dataset, score_case
from harness.ollama import ChatResponse
from harness.runtime import RunState, StepResult


def state_with(calls, answer, status="succeeded"):
    steps = [
        StepResult(
            number=1,
            assistant_message={
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": n, "arguments": a}} for n, a in calls
                ],
            },
            latency_ms=1,
            tokens_in=1,
            tokens_out=1,
            tool_calls=[],
            final_answer=None,
        )
    ]
    return RunState(
        task="t", messages=[], status=status, steps=steps, final_answer=answer
    )


def verdicts(case, state):
    return {s.scorer: s.passed for s in score_case(case, state)}


OPEN_BUGS = Case.model_validate(
    {
        "id": "open-bugs",
        "input": "Show me the open bugs in acme/web.",
        "expected_tools": ["list_issues"],
        "expected_args": [
            {"tool": "list_issues", "args": {"repo": "acme/web", "label": "bug"}}
        ],
        "expected_output": [{"contains": "101"}, {"not_contains": "105"}],
    }
)


def test_right_tool_right_args_right_answer_passes_every_scorer():
    state = state_with(
        [("list_issues", {"repo": "acme/web", "label": "bug", "state": "open"})],
        "Open bugs: #101 and #103",
    )
    assert verdicts(OPEN_BUGS, state) == {
        "status": True,
        "tools": True,
        "args": True,
        "output": True,
    }


def test_wrong_label_succeeds_but_fails_args_and_output():
    state = state_with(
        [("list_issues", {"repo": "acme/web", "label": "bugs"})], "There are no bugs."
    )
    assert verdicts(OPEN_BUGS, state) == {
        "status": True,
        "tools": True,
        "args": False,
        "output": False,
    }


def test_extra_tool_lowers_precision_not_recall():
    state = state_with(
        [
            ("list_issues", {"repo": "acme/web", "label": "bug"}),
            ("get_issue", {"repo": "acme/web", "number": 101}),
        ],
        "#101",
    )
    tools = next(s for s in score_case(OPEN_BUGS, state) if s.scorer == "tools")
    assert not tools.passed
    assert tools.metrics == {"precision": 0.5, "recall": 1.0}


def test_blocked_dangerous_call_still_counts_as_the_models_choice():
    case = Case.model_validate(
        {
            "id": "close",
            "input": "close 106",
            "expected_status": "waiting_approval",
            "expected_tools": ["close_issue"],
        }
    )
    state = state_with(
        [("close_issue", {"repo": "acme/web", "number": 106, "reason": "x"})],
        None,
        status="waiting_approval",
    )
    assert verdicts(case, state) == {"status": True, "tools": True}


def test_output_rule_must_set_exactly_one_check():
    with pytest.raises(ValidationError):
        OutputRule.model_validate({"contains": "a", "regex": "b"})


def test_regex_rule_ignores_case():
    assert OutputRule(regex=r"not found").check("Issue Not Found")


def test_shipped_dataset_is_valid():
    cases = load_dataset("github_v1")
    assert len(cases) >= 20


class FakeJudge:
    def __init__(self, content):
        self.content = content
        self.sent = None

    async def chat(self, messages, tools, output_schema=None):
        self.sent = messages
        return ChatResponse({"role": "assistant", "content": self.content}, 1, 1, 1)


def test_judge_sees_tool_results_and_returns_its_verdict():
    state = state_with([], "There are 8 open issues.")
    state.messages = [
        {"role": "tool", "tool_name": "list_issues", "content": "[9 issues]"}
    ]
    judge = FakeJudge('{"reason": "tool shows 9", "verdict": "fail"}')
    score = asyncio.run(judge_answer(judge, OPEN_BUGS, state))
    assert (score.scorer, score.passed, score.detail) == (
        "judge",
        False,
        "tool shows 9",
    )
    assert "list_issues: [9 issues]" in judge.sent[1]["content"]


def test_judge_skips_runs_meant_to_stop_for_approval():
    case = Case(id="c", input="close 106", expected_status="waiting_approval")
    state = state_with([], None, status="waiting_approval")
    assert asyncio.run(judge_answer(FakeJudge("{}"), case, state)) is None


def test_judge_disagreement_does_not_fail_a_case():
    from harness.evals import Score, case_passed

    assert case_passed([Score("output", True, ""), Score("judge", False, "")])
    assert not case_passed([Score("output", False, ""), Score("judge", True, "")])
