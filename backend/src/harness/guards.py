import json
from dataclasses import dataclass
from typing import Literal

from harness.registry import ToolRegistry

MAX_IDENTICAL_CALLS = 2

GuardName = Literal["max_steps", "loop_detected", "timeout", "needs_approval"]


# Why the harness stopped a run on its own: which guard fired, and a readable reason.
@dataclass(frozen=True)
class GuardStop:
    guard: GuardName
    detail: str


# A tool call's identity: tool name plus arguments with keys sorted, so argument order doesn't matter.
def call_key(name: str, arguments: dict) -> str:
    return f"{name}:{json.dumps(arguments, sort_keys=True)}"


# Runs before every tool call: blocks dangerous tools (unless a human approved) and repeated identical calls.
def check_tool_call(
    registry: ToolRegistry,
    earlier_keys: list[str],
    name: str,
    arguments: dict,
    approved: bool = False,
) -> GuardStop | None:
    if registry.permission(name) == "dangerous" and not approved:
        return GuardStop(
            "needs_approval", f"{name} is dangerous and needs human approval"
        )
    key = call_key(name, arguments)
    if earlier_keys.count(key) >= MAX_IDENTICAL_CALLS:
        return GuardStop(
            "loop_detected",
            f"{name} already called {MAX_IDENTICAL_CALLS} times with {json.dumps(arguments, sort_keys=True)}",
        )
    return None
