from harness.registry import ToolRegistry
from harness.tools.calculator import calculator
from harness.tools.github import close_issue, get_issue, list_issues


# Registry with every built-in tool; later phases restrict this per agent version.
def default_registry() -> ToolRegistry:
    return ToolRegistry([calculator, list_issues, get_issue, close_issue])
