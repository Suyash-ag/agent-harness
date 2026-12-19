import ast
import operator
from typing import Annotated

from pydantic import Field

from harness.registry import tool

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


# Walks the parsed expression and computes it, allowing only numbers and arithmetic operators.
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


# Tool: evaluates an arithmetic expression safely (never uses eval).
@tool("Evaluate an arithmetic expression. Supports + - * / % ** and parentheses.")
def calculator(
    expression: Annotated[str, Field(description="e.g. (17 * 23) + 4")],
) -> str:
    return str(_evaluate(ast.parse(expression, mode="eval").body))
