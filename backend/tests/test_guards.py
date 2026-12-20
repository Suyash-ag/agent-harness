import asyncio
import itertools

from harness.ollama import ChatResponse
from harness.runtime import OllamaRuntime, new_run, run
from harness.tools import default_registry


class ScriptedModel:
    def __init__(self, replies, delay_s=0.0):
        self._replies = iter(replies)
        self._delay_s = delay_s

    async def chat(self, messages, tools):
        await asyncio.sleep(self._delay_s)
        return ChatResponse(next(self._replies), 10, 5, 1)


def call(name, **arguments):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def answer(text):
    return {"role": "assistant", "content": text}


class NullJournal:
    async def model_replied(self, step):
        pass

    async def tool_started(self, index, name, arguments):
        pass

    async def tool_finished(self, record):
        pass


def run_with(replies, max_steps=10, timeout_s=5.0, delay_s=0.0):
    runtime = OllamaRuntime(ScriptedModel(replies, delay_s), default_registry())
    return asyncio.run(
        run(runtime, new_run("task"), max_steps, timeout_s, NullJournal())
    )


def executed(state):
    return [c.name for s in state.steps for c in s.tool_calls]


def test_third_identical_call_is_blocked_even_with_reordered_arguments():
    state = run_with(
        [
            call("get_issue", repo="acme/web", number=999),
            call("get_issue", number=999, repo="acme/web"),
            call("get_issue", number=999, repo="acme/web"),
        ]
    )
    assert state.status == "loop_detected"
    assert executed(state) == ["get_issue", "get_issue"]


def test_same_tool_with_different_arguments_is_not_a_loop():
    state = run_with(
        [
            call("calculator", expression="1+1"),
            call("calculator", expression="2+2"),
            call("calculator", expression="3+3"),
            answer("done"),
        ]
    )
    assert state.status == "succeeded"


def test_dangerous_tool_waits_for_approval_without_running():
    state = run_with([call("close_issue", repo="acme/web", number=101, reason="x")])
    assert state.status == "waiting_approval"
    assert state.stop.guard == "needs_approval"
    assert executed(state) == []


def test_max_steps_stops_a_run_that_never_answers():
    replies = (call("calculator", expression=f"{n}+1") for n in itertools.count())
    state = run_with(replies, max_steps=3)
    assert state.status == "max_steps"
    assert len(state.steps) == 3


def test_slow_model_hits_wall_clock_timeout():
    state = run_with([answer("too late")], timeout_s=0.05, delay_s=1.0)
    assert state.status == "timeout"
    assert state.steps == []
