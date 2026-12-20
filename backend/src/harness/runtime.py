import asyncio
import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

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
def new_run(task: str, system_prompt: str = SYSTEM_PROMPT) -> RunState:
    return RunState(
        task=task,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task},
        ],
    )


# Where the loop reports progress the moment it happens, so a crash loses at most the tool call in flight.
class Journal(Protocol):
    # Called with the model's reply before any tool it asked for runs.
    async def model_replied(self, step: StepResult) -> None: ...

    # Called just before a tool runs; index is the call's position in the model's reply.
    async def tool_started(self, index: int, name: str, arguments: dict) -> None: ...

    # Called right after the tool returns.
    async def tool_finished(self, record: ToolCallRecord) -> None: ...


# What every runtime offers: drive a fresh run to its end, journaling as it goes.
class Runtime(Protocol):
    # Runs until a final answer, a guard stop, max_steps or the timeout, and sets the run's status.
    async def drive(
        self, state: RunState, max_steps: int, timeout_s: float, journal: Journal
    ) -> RunState: ...


# Tool calls from the last model reply that never finished, found when a run is rebuilt for resume.
@dataclass
class Pending:
    calls: list[tuple[int, dict]]
    first_was_started: bool


# Runs one agent turn against an Ollama model using the tools in a registry.
class OllamaRuntime:
    # Keeps the model client and the tools this agent is allowed to use.
    def __init__(self, client: OllamaClient, registry: ToolRegistry):
        self._client = client
        self._registry = registry

    # Drives a fresh run with the harness's own loop.
    async def drive(
        self, state: RunState, max_steps: int, timeout_s: float, journal: Journal
    ) -> RunState:
        return await run(self, state, max_steps, timeout_s, journal)

    # One turn: ask the model, journal its reply, then guard-check and run each tool it requested.
    async def step(self, state: RunState, journal: Journal) -> StepResult:
        response = await self._client.chat(state.messages, self._registry.schemas())
        message = response.message
        state.messages.append(message)
        result = StepResult(
            number=len(state.steps) + 1,
            assistant_message=message,
            latency_ms=response.latency_ms,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
            tool_calls=[],
            final_answer=None,
        )
        state.steps.append(result)
        await journal.model_replied(result)
        calls = message.get("tool_calls") or []
        if not calls:
            result.final_answer = message.get("content", "")
            return result
        result.stop = await self.run_calls(
            state, result, list(enumerate(calls)), journal
        )
        return result

    # Finishes the tool calls a crashed or paused run left behind, without asking the model again.
    async def resume_calls(
        self, state: RunState, pending: Pending, journal: Journal, approved: bool
    ) -> GuardStop | None:
        step = state.steps[-1]
        index, first = pending.calls[0]
        name = first["function"]["name"]
        if (
            pending.first_was_started
            and self._registry.permission(name) != "read"
            and not approved
        ):
            step.stop = GuardStop(
                "needs_approval",
                f"{name} (call {index}) started before the crash and may already have run",
            )
            return step.stop
        step.stop = await self.run_calls(state, step, pending.calls, journal, approved)
        return step.stop

    # Runs tool calls in order, journaling each one; stops at the first call a guard blocks.
    async def run_calls(
        self,
        state: RunState,
        step: StepResult,
        calls: list[tuple[int, dict]],
        journal: Journal,
        approved: bool = False,
    ) -> GuardStop | None:
        for index, call in calls:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            stop = check_tool_call(
                self._registry, state.call_keys(), name, arguments, approved
            )
            if stop:
                return stop
            await journal.tool_started(index, name, arguments)
            started = time.perf_counter()
            result = self._registry.invoke(name, arguments)
            tool_ms = int((time.perf_counter() - started) * 1000)
            state.messages.append(
                {"role": "tool", "tool_name": name, "content": result.output}
            )
            record = ToolCallRecord(
                name=name, arguments=arguments, result=result, latency_ms=tool_ms
            )
            step.tool_calls.append(record)
            await journal.tool_finished(record)
        return None


# Ends the run because a guard fired: remembers why and sets the matching status.
def stop_run(state: RunState, stop: GuardStop) -> RunState:
    state.stop = stop
    state.status = STATUS_FOR_GUARD[stop.guard]
    return state


# The agent loop: finish any pending calls, then step until a final answer, a guard stop, max_steps, or the timeout.
async def run(
    runtime: OllamaRuntime,
    state: RunState,
    max_steps: int,
    timeout_s: float,
    journal: Journal,
    pending: Pending | None = None,
    approved: bool = False,
) -> RunState:
    deadline = asyncio.timeout(timeout_s)
    try:
        async with deadline:
            if pending:
                stop = await runtime.resume_calls(state, pending, journal, approved)
                if stop:
                    return stop_run(state, stop)
            while True:
                last = state.steps[-1] if state.steps else None
                if last and last.final_answer is not None:
                    state.final_answer = last.final_answer
                    state.status = "succeeded"
                    return state
                if last and last.stop:
                    return stop_run(state, last.stop)
                if len(state.steps) >= max_steps:
                    break
                await runtime.step(state, journal)
    except TimeoutError:
        if not deadline.expired():
            raise
        return stop_run(state, GuardStop("timeout", f"run exceeded {timeout_s}s"))
    return stop_run(
        state, GuardStop("max_steps", f"no final answer after {max_steps} steps")
    )
