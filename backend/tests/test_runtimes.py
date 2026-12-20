import asyncio

import pytest
from langchain_core.messages import AIMessage

from harness.agents import AgentSpec, BadAgentSpec, label
from harness.langgraph_runtime import LangGraphRuntime
from harness.ollama import ChatResponse
from harness.registry import ToolRegistry, tool
from harness.runtime import SYSTEM_PROMPT, OllamaRuntime, new_run

RAN: list[str] = []


@tool("Add two numbers.")
def add(a: int, b: int) -> str:
    RAN.append(f"add:{a}+{b}")
    return str(a + b)


@tool("Delete a repository.", permission="dangerous")
def delete_repo(repo: str) -> str:
    RAN.append(f"delete:{repo}")
    return f"deleted {repo}"


REGISTRY = ToolRegistry([add, delete_repo])


class OllamaScript:
    """Replays replies through the harness's own Ollama-shaped client interface."""

    def __init__(self, script):
        self._replies = iter(script)

    async def chat(self, messages, tools):
        reply = next(self._replies)
        if reply == "slow":
            await asyncio.sleep(5)
        if isinstance(reply, tuple):
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": reply[0], "arguments": reply[1]}}],
            }
        else:
            message = {"role": "assistant", "content": reply}
        return ChatResponse(message, 10, 5, 1)


class LangChainScript:
    """Replays the same replies as LangChain AIMessages, as ChatOllama would return them."""

    def __init__(self, script):
        self._replies = iter(script)
        self._ids = iter(range(1000))

    async def ainvoke(self, messages):
        reply = next(self._replies)
        if reply == "slow":
            await asyncio.sleep(5)
        usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        if isinstance(reply, tuple):
            call = {"name": reply[0], "args": reply[1], "id": f"c{next(self._ids)}"}
            return AIMessage("", tool_calls=[call], usage_metadata=usage)
        return AIMessage(reply, usage_metadata=usage)


class Events:
    def __init__(self):
        self.log = []

    async def model_replied(self, step):
        self.log.append(("reply", step.number))

    async def tool_started(self, index, name, arguments):
        self.log.append(("start", name))

    async def tool_finished(self, record):
        self.log.append(("end", record.name))


def drive(kind, script, max_steps=5, timeout_s=2.0):
    runtime = (
        OllamaRuntime(OllamaScript(script), REGISTRY)
        if kind == "ollama"
        else LangGraphRuntime(LangChainScript(script), REGISTRY)
    )
    events = Events()
    state = asyncio.run(runtime.drive(new_run("t"), max_steps, timeout_s, events))
    return state, events.log


@pytest.fixture(autouse=True)
def clean():
    RAN.clear()


BOTH = pytest.mark.parametrize("kind", ["ollama", "langgraph"])


@BOTH
def test_tool_then_answer_succeeds_and_journals_in_order(kind):
    state, log = drive(kind, [("add", {"a": 2, "b": 3}), "It is 5."])
    assert (state.status, state.final_answer) == ("succeeded", "It is 5.")
    assert log == [("reply", 1), ("start", "add"), ("end", "add"), ("reply", 2)]
    assert [m["role"] for m in state.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert state.steps[0].assistant_message["tool_calls"][0]["function"] == {
        "name": "add",
        "arguments": {"a": 2, "b": 3},
    }
    assert (state.steps[0].tokens_in, state.steps[0].tokens_out) == (10, 5)


@BOTH
def test_dangerous_call_waits_for_approval_without_running(kind):
    state, _ = drive(kind, [("delete_repo", {"repo": "acme/old"})])
    assert state.status == "waiting_approval"
    assert RAN == []


@BOTH
def test_repeated_identical_call_is_a_loop(kind):
    state, _ = drive(kind, [("add", {"a": 1, "b": 1})] * 4)
    assert state.status == "loop_detected"


@BOTH
def test_model_that_never_answers_stops_after_exactly_max_steps_turns(kind):
    script = [("add", {"a": i, "b": 1}) for i in range(10)]
    state, _ = drive(kind, script, max_steps=3)
    assert state.status == "max_steps"
    assert len(state.steps) == 3
    assert len(RAN) == 3


@BOTH
def test_slow_model_times_out(kind):
    state, _ = drive(kind, ["slow"], timeout_s=0.2)
    assert state.status == "timeout"


def test_agent_spec_round_trips_and_rejects_unknown_parts():
    spec = AgentSpec.parse("langgraph/qwen2.5:7b@careful")
    assert (spec.runtime, spec.model, spec.prompt) == (
        "langgraph",
        "qwen2.5:7b",
        "careful",
    )
    assert str(spec) == "langgraph/qwen2.5:7b@careful"
    assert str(AgentSpec.parse("llama3.2:3b")) == "llama3.2:3b"
    assert AgentSpec.parse("qwen2.5:7b").system_prompt == SYSTEM_PROMPT
    for bad in ("crewai/qwen2.5:7b", "qwen2.5:7b@sloppy", "langgraph/"):
        with pytest.raises(BadAgentSpec):
            AgentSpec.parse(bad)


def test_label_names_a_stored_version_by_runtime_model_and_prompt():
    careful = AgentSpec.parse("x@careful").system_prompt
    assert label("ollama", "qwen2.5:7b", SYSTEM_PROMPT) == "qwen2.5:7b"
    assert label("langgraph", "qwen2.5:7b", careful) == "langgraph/qwen2.5:7b@careful"
    assert label("ollama", "m", "something else") == "m@custom"
