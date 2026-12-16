import ast
import operator
from dataclasses import dataclass


@dataclass
class ToolResult:
    ok: bool
    output: str


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_MAX_EXPONENT = 100


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"exponent too large: {right}")
        return _OPERATORS[type(node.op)](left, right)
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    return str(_evaluate(ast.parse(expression, mode="eval").body))


TOOLS = {
    "calculator": {
        "fn": calculator,
        "schema": {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Evaluate an arithmetic expression. Supports + - * / % ** and parentheses.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "e.g. (17 * 23) + 4",
                        }
                    },
                    "required": ["expression"],
                },
            },
        },
    },
}


def tool_schemas() -> list[dict]:
    return [tool["schema"] for tool in TOOLS.values()]


def run_tool(name: str, arguments: dict) -> ToolResult:
    tool = TOOLS.get(name)
    if tool is None:
        return ToolResult(ok=False, output=f"unknown tool: {name}")
    try:
        return ToolResult(ok=True, output=tool["fn"](**arguments))
    except Exception as exc:  # noqa: BLE001 - any tool failure is reported back to the model
        return ToolResult(ok=False, output=f"{type(exc).__name__}: {exc}")
