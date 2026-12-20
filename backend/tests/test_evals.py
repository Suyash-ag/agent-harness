import pytest
from pydantic import ValidationError

from harness.evals import Case, OutputRule, load_dataset, score_case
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
