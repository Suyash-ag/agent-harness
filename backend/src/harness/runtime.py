import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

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


# The whole run: the task, the message history sent to the model, status, and every step so far.
@dataclass
class RunState:
    task: str
    messages: list[dict]
    status: Literal["running", "succeeded", "max_steps"] = "running"
    steps: list[StepResult] = field(default_factory=list)
    final_answer: str | None = None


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

    # One turn: ask the model, run any tools it requested, append everything to the history.
    async def step(self, state: RunState) -> StepResult:
        response = await self._client.chat(state.messages, self._registry.schemas())
        message = response.message
        state.messages.append(message)

        records = []
        for call in message.get("tool_calls") or []:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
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
            final_answer=None if records else message.get("content", ""),
        )


# The agent loop: keep stepping until the model gives a final answer or max_steps is reached.
async def run(
    runtime: OllamaRuntime,
    state: RunState,
    max_steps: int,
    on_step: Callable[[StepResult], Awaitable[None]],
) -> RunState:
    while len(state.steps) < max_steps:
        result = await runtime.step(state)
        state.steps.append(result)
        await on_step(result)
        if result.final_answer is not None:
            state.final_answer = result.final_answer
            state.status = "succeeded"
            return state
    state.status = "max_steps"
    return state
