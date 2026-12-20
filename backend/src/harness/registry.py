import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

Permission = Literal["read", "write", "dangerous"]
ErrorKind = Literal["unknown_tool", "invalid_args", "tool_error"]


# Outcome of one tool call: the text the model sees, plus an error kind when it failed.
@dataclass(frozen=True)
class ToolResult:
    output: str
    error: ErrorKind | None = None

    # True when the tool ran and returned normally.
    @property
    def ok(self) -> bool:
        return self.error is None


# A Python function wrapped with what the harness needs: name, description, permission, argument model.
@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    permission: Permission
    fn: Callable[..., Any]
    args_model: type[BaseModel]

    # The tool definition in the JSON shape the model expects in its "tools" list.
    def schema(self) -> dict:
        parameters = self.args_model.model_json_schema()
        parameters.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }


# Decorator: turns a plain function into a Tool, building its argument schema from the type hints.
def tool(
    description: str, permission: Permission = "read"
) -> Callable[[Callable], Tool]:
    # Reads the function signature and creates a strict Pydantic model for its arguments.
    def wrap(fn: Callable) -> Tool:
        fields = {
            name: (
                param.annotation,
                ... if param.default is inspect.Parameter.empty else param.default,
            )
            for name, param in inspect.signature(fn).parameters.items()
        }
        args_model = create_model(
            f"{fn.__name__}_args", __config__=ConfigDict(extra="forbid"), **fields
        )
        return Tool(fn.__name__, description, permission, fn, args_model)

    return wrap


# Short, model-readable list of what was wrong with the arguments.
def _describe(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in err['loc']) or 'arguments'}: {err['msg']}"
        for err in exc.errors()
    )


# The set of tools an agent may use; the only place tools get invoked.
class ToolRegistry:
    # Indexes the given tools by name.
    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}

    # Definitions of every tool, sent to the model on each call.
    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    # The permission level of a tool, or None if no such tool exists.
    def permission(self, name: str) -> Permission | None:
        found = self._tools.get(name)
        return found.permission if found else None

    # Validates the model's arguments, runs the tool, and turns every failure into a ToolResult.
    def invoke(self, name: str, arguments: Any) -> ToolResult:
        found = self._tools.get(name)
        if found is None:
            return ToolResult(f"unknown tool: {name}", "unknown_tool")
        try:
            args = found.args_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolResult(f"invalid arguments: {_describe(exc)}", "invalid_args")
        try:
            value = found.fn(**dict(args))
        except Exception as exc:  # noqa: BLE001 - any tool failure is reported back to the model
            return ToolResult(f"{type(exc).__name__}: {exc}", "tool_error")
        return ToolResult(value if isinstance(value, str) else json.dumps(value))
