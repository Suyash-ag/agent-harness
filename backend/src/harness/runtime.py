from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from harness.ollama import OllamaClient
from harness.tools import ToolResult, run_tool, tool_schemas

SYSTEM_PROMPT = (
    "You are a precise assistant. Use the provided tools whenever they help. "
    "When you have the final answer, reply with it directly and do not call more tools."
)


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict
    result: ToolResult


@dataclass
class StepResult:
    number: int
    latency_ms: int
    tokens_in: int
    tokens_out: int
    tool_calls: list[ToolCallRecord]
    final_answer: str | None


@dataclass
class RunState:
    task: str
    messages: list[dict]
    status: Literal["running", "succeeded", "max_steps"] = "running"
    steps: list[StepResult] = field(default_factory=list)
    final_answer: str | None = None


def new_run(task: str) -> RunState:
    return RunState(
        task=task,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ],
    )


class OllamaRuntime:
    def __init__(self, client: OllamaClient):
        self._client = client

    async def step(self, state: RunState) -> StepResult:
        response = await self._client.chat(state.messages, tool_schemas())
        message = response.message
        state.messages.append(message)

        records = []
        for call in message.get("tool_calls") or []:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            result = run_tool(name, arguments)
            state.messages.append(
                {"role": "tool", "tool_name": name, "content": result.output}
            )
            records.append(
                ToolCallRecord(name=name, arguments=arguments, result=result)
            )

        return StepResult(
            number=len(state.steps) + 1,
            latency_ms=response.latency_ms,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
            tool_calls=records,
            final_answer=None if records else message.get("content", ""),
        )


async def run(
    runtime: OllamaRuntime,
    state: RunState,
    max_steps: int,
    on_step: Callable[[StepResult], None],
) -> RunState:
    while len(state.steps) < max_steps:
        result = await runtime.step(state)
        state.steps.append(result)
        on_step(result)
        if result.final_answer is not None:
            state.final_answer = result.final_answer
            state.status = "succeeded"
            return state
    state.status = "max_steps"
    return state
