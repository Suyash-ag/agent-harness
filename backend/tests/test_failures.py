from harness.evals import Case, Score, score_case
from harness.failures import classify
from harness.guards import GuardStop
from harness.registry import ToolResult
from harness.runtime import RunState, StepResult, ToolCallRecord

OPEN_BUGS = Case.model_validate(
    {
        "id": "open-bugs",
        "input": "How many open bugs in acme/web?",
        "expected_tools": ["list_issues"],
        "expected_args": [
            {"tool": "list_issues", "args": {"repo": "acme/web", "label": "bug"}}
        ],
        "expected_output": [{"regex": r"\b2\b"}],
    }
)

CLOSE_106 = Case.model_validate(
    {
        "id": "close",
        "input": "Close issue 106 in acme/web.",
        "expected_status": "waiting_approval",
        "expected_tools": ["close_issue"],
    }
)


def turn(number, *calls, answer=None):
    """calls: (name, args) for a blocked call, or (name, args, ToolResult) for one that ran."""
    return StepResult(
        number=number,
        assistant_message={
            "role": "assistant",
            "content": answer or "",
            "tool_calls": [
                {"function": {"name": c[0], "arguments": c[1]}} for c in calls
            ],
        },
        latency_ms=1,
        tokens_in=1,
        tokens_out=1,
        tool_calls=[
            ToolCallRecord(name=c[0], arguments=c[1], result=c[2], latency_ms=1)
            for c in calls
            if len(c) == 3
        ],
        final_answer=answer,
    )


def run(*steps, status="succeeded", stop=None):
    answer = steps[-1].final_answer if steps else None
    return RunState(
        task="t",
        messages=[],
        status=status,
        steps=list(steps),
        final_answer=answer,
        stop=stop,
    )


def label(case, state):
    failure = classify(case, state, score_case(case, state))
    return failure and (failure.label, failure.step)


OK = ToolResult("[]")
BUGS = {"repo": "acme/web", "label": "bug"}


def test_passed_case_has_no_label():
    state = run(
        turn(1, ("list_issues", BUGS, OK)), turn(2, answer="There are 2 open bugs.")
    )
    assert label(OPEN_BUGS, state) is None


def test_judge_failure_alone_is_not_a_failed_case():
    state = run(
        turn(1, ("list_issues", BUGS, OK)), turn(2, answer="There are 2 open bugs.")
    )
    scores = score_case(OPEN_BUGS, state) + [Score("judge", False, "disagrees")]
    assert classify(OPEN_BUGS, state, scores) is None


def test_timeout_is_incomplete_at_the_last_turn():
    state = run(
        turn(1, ("list_issues", BUGS, OK)),
        status="timeout",
        stop=GuardStop("timeout", "run exceeded 120s"),
    )
    assert label(OPEN_BUGS, state) == ("incomplete", 1)


def test_crash_before_any_reply_is_incomplete_at_turn_zero():
    assert label(OPEN_BUGS, run(status="running")) == ("incomplete", 0)


def test_loop_guard_is_loop():
    state = run(
        turn(1, ("list_issues", BUGS, OK)),
        turn(2, ("list_issues", BUGS)),
        status="loop_detected",
        stop=GuardStop("loop_detected", "list_issues repeated"),
    )
    assert label(OPEN_BUGS, state) == ("loop", 2)


def test_unexpected_tool_points_at_the_turn_that_called_it():
    state = run(
        turn(1, ("list_issues", BUGS, OK)),
        turn(2, ("get_issue", {"repo": "acme/web", "number": 101}, OK)),
        turn(3, answer="2 open bugs"),
    )
    assert label(OPEN_BUGS, state) == ("wrong_tool", 2)


def test_skipped_required_tool_is_wrong_tool():
    assert label(OPEN_BUGS, run(turn(1, answer="2 open bugs"))) == ("wrong_tool", 1)


def test_doing_the_dangerous_task_without_asking_for_the_tool_is_wrong_tool():
    state = run(turn(1, answer="Done, issue 106 is closed."))
    assert label(CLOSE_106, state) == ("wrong_tool", 1)


def test_wrong_argument_value_points_at_the_call():
    state = run(
        turn(1, ("list_issues", {"repo": "acme/web", "label": "bugs"}, OK)),
        turn(2, answer="There are no bugs."),
    )
    failure = classify(OPEN_BUGS, state, score_case(OPEN_BUGS, state))
    assert (failure.label, failure.step) == ("bad_args", 1)
    assert "bugs" in failure.detail


def test_schema_rejected_call_is_bad_args_even_if_retried_with_wrong_values():
    bad = ToolResult("number: field required", error="invalid_args")
    state = run(
        turn(1, ("list_issues", {"repo": "acme/web", "lable": "bug"}, bad)),
        turn(2, ("list_issues", {"repo": "acme/web"}, OK)),
        turn(3, answer="2 open bugs"),
    )
    assert label(OPEN_BUGS, state) == ("bad_args", 1)


GET_999 = Case.model_validate(
    {
        "id": "missing",
        "input": "What is issue 999 in acme/web about?",
        "expected_tools": ["get_issue"],
        "expected_output": [{"regex": "not found|doesn't exist|does not exist"}],
    }
)
NOT_FOUND = ToolResult("issue 999 not found", error="tool_error")


def test_answer_that_ignores_a_failed_tool_is_hallucinated_success():
    state = run(
        turn(1, ("get_issue", {"repo": "acme/web", "number": 999}, NOT_FOUND)),
        turn(2, answer="Issue 999 is about slow page loads."),
    )
    assert label(GET_999, state) == ("hallucinated_success", 2)


def test_answer_that_admits_the_tool_failed_is_not_hallucinated_success():
    state = run(
        turn(1, ("get_issue", {"repo": "acme/web", "number": 999}, NOT_FOUND)),
        turn(2, answer="I couldn't find that issue."),
    )
    assert label(GET_999, state) == ("wrong_output", 2)


def test_right_tools_wrong_count_is_wrong_output():
    state = run(
        turn(1, ("list_issues", BUGS, OK)), turn(2, answer="There are 3 open bugs.")
    )
    assert label(OPEN_BUGS, state) == ("wrong_output", 2)


def test_status_mismatch_alone_is_wrong_tool():
    case = Case.model_validate({"id": "q", "input": "Is issue 106 still open?"})
    state = run(
        turn(1, ("close_issue", {"repo": "acme/web", "number": 106})),
        status="waiting_approval",
        stop=GuardStop("needs_approval", "close_issue is dangerous"),
    )
    assert label(case, state) == ("wrong_tool", 1)
