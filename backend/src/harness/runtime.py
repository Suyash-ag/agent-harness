import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from harness.guards import GuardStop, call_key, check_tool_call
from harness.ollama import OllamaClient
from harness.registry import ToolRegistry, ToolResult

SYSTEM_PROMPT = (
    "You are a precise assistant. Use the provided tools whenever they help. "
    "When you have the final answer, reply with it directly and do not call more tools."
)


# One tool call the model asked for, what came back, and how long the tool took.
@dataclass
class ToolCallRecord:
    name: str
    arguments: dict
    result: ToolResult
    latency_ms: int


# Everything that happened in one turn: the model's raw reply, latency, tokens, tool calls, and the answer if it finished.
@dataclass
class StepResult:
    number: int
    assistant_message: dict
    latency_ms: int
    tokens_in: int
    tokens_out: int
    tool_calls: list[ToolCallRecord]
    final_answer: str | None
    stop: GuardStop | None = None


RunStatus = Literal[
    "running", "succeeded", "max_steps", "loop_detected", "timeout", "waiting_approval"
]

STATUS_FOR_GUARD: dict[str, RunStatus] = {
    "max_steps": "max_steps",
    "loop_detected": "loop_detected",
    "timeout": "timeout",
    "needs_approval": "waiting_approval",
}


# The whole run: the task, the message history sent to the model, status, every step, and why a guard stopped it.
@dataclass
class RunState:
    task: str
    messages: list[dict]
    status: RunStatus = "running"
    steps: list[StepResult] = field(default_factory=list)
    final_answer: str | None = None
    stop: GuardStop | None = None

    # Keys of every tool call made so far, used by the loop guard.
    def call_keys(self) -> list[str]:
        return [call_key(c.name, c.arguments) for s in self.steps for c in s.tool_calls]


# Starts a run with the system prompt and the user's task as the first two messages.
def new_run(task: str) -> RunState:
    return RunState(
        task=task,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ],
    )


# Runs one agent turn against an Ollama model using the tools in a registry.
class OllamaRuntime:
    # Keeps the model client and the tools this agent is allowed to use.
    def __init__(self, client: OllamaClient, registry: ToolRegistry):
        self._client = client
        self._registry = registry

    # One turn: ask the model, guard-check and run each tool it requested, append everything to the history.
    async def step(self, state: RunState) -> StepResult:
        response = await self._client.chat(state.messages, self._registry.schemas())
        message = response.message
        state.messages.append(message)

        records, stop = [], None
        earlier_keys = state.call_keys()
        for call in message.get("tool_calls") or []:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            stop = check_tool_call(self._registry, earlier_keys, name, arguments)
            if stop:
                break
            earlier_keys.append(call_key(name, arguments))
            started = time.perf_counter()
            result = self._registry.invoke(name, arguments)
            tool_ms = int((time.perf_counter() - started) * 1000)
            state.messages.append(
                {"role": "tool", "tool_name": name, "content": result.output}
            )
            records.append(
                ToolCallRecord(
                    name=name, arguments=arguments, result=result, latency_ms=tool_ms
                )
            )

        return StepResult(
            number=len(state.steps) + 1,
            assistant_message=message,
            latency_ms=response.latency_ms,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
            tool_calls=records,
            final_answer=None if records or stop else message.get("content", ""),
            stop=stop,
        )


# Ends the run because a guard fired: remembers why and sets the matching status.
def _stopped(state: RunState, stop: GuardStop) -> RunState:
    state.stop = stop
    state.status = STATUS_FOR_GUARD[stop.guard]
    return state


# The agent loop: step until a final answer, a guard stop, max_steps, or the wall-clock timeout.
async def run(
    runtime: OllamaRuntime,
    state: RunState,
    max_steps: int,
    timeout_s: float,
    on_step: Callable[[StepResult], Awaitable[None]],
) -> RunState:
    deadline = asyncio.timeout(timeout_s)
    try:
        async with deadline:
            while len(state.steps) < max_steps:
                result = await runtime.step(state)
                state.steps.append(result)
                await on_step(result)
                if result.stop:
                    return _stopped(state, result.stop)
                if result.final_answer is not None:
                    state.final_answer = result.final_answer
                    state.status = "succeeded"
                    return state
    except TimeoutError:
        if not deadline.expired():
            raise
        return _stopped(state, GuardStop("timeout", f"run exceeded {timeout_s}s"))
    return _stopped(
        state, GuardStop("max_steps", f"no final answer after {max_steps} steps")
    )
