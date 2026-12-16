from harness.tools import run_tool


def test_calculator_evaluates_arithmetic():
    assert run_tool("calculator", {"expression": "(17 * 23) + 4"}).output == "395"


def test_calculator_rejects_code_instead_of_running_it():
    result = run_tool(
        "calculator", {"expression": "__import__('os').system('echo pwned')"}
    )
    assert not result.ok and "unsupported" in result.output


def test_calculator_rejects_huge_exponent():
    assert not run_tool("calculator", {"expression": "9 ** 9 ** 9"}).ok


def test_bad_arguments_become_error_result_not_exception():
    result = run_tool("calculator", {"expr": "1+1"})
    assert not result.ok and result.output.startswith("TypeError")


def test_unknown_tool_is_an_error_result():
    assert run_tool("delete_repo", {}).output == "unknown tool: delete_repo"
