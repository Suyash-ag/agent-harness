import json

from harness.tools import default_registry

registry = default_registry()


def test_calculator_evaluates_arithmetic():
    assert (
        registry.invoke("calculator", {"expression": "(17 * 23) + 4"}).output == "395"
    )


def test_calculator_rejects_code_instead_of_running_it():
    result = registry.invoke(
        "calculator", {"expression": "__import__('os').system('echo pwned')"}
    )
    assert result.error == "tool_error" and "unsupported" in result.output


def test_calculator_rejects_huge_exponent():
    assert (
        registry.invoke("calculator", {"expression": "9 ** 9 ** 9"}).error
        == "tool_error"
    )


def test_misnamed_argument_is_invalid_args_not_a_crash():
    result = registry.invoke("calculator", {"expr": "1+1"})
    assert result.error == "invalid_args"
    assert "expression" in result.output and "expr" in result.output


def test_wrong_argument_type_is_invalid_args():
    result = registry.invoke("get_issue", {"repo": "acme/web", "number": "one-oh-one"})
    assert result.error == "invalid_args" and "number" in result.output


def test_value_outside_enum_is_invalid_args():
    assert (
        registry.invoke("list_issues", {"repo": "acme/web", "state": "pending"}).error
        == "invalid_args"
    )


def test_unknown_tool_is_reported():
    result = registry.invoke("delete_repo", {})
    assert (
        result.error == "unknown_tool" and result.output == "unknown tool: delete_repo"
    )


def test_list_issues_filters_by_state_and_label():
    result = registry.invoke("list_issues", {"repo": "acme/web", "label": "bug"})
    assert [i["number"] for i in json.loads(result.output)] == [101, 103, 104, 107]


def test_unknown_repository_is_a_tool_error():
    result = registry.invoke("list_issues", {"repo": "acme/nope"})
    assert result.error == "tool_error" and "repository not found" in result.output


def test_schema_is_built_from_type_hints():
    schemas = {
        s["function"]["name"]: s["function"]["parameters"] for s in registry.schemas()
    }
    list_params = schemas["list_issues"]
    assert list_params["required"] == ["repo"]
    assert list_params["properties"]["state"]["enum"] == ["open", "closed", "all"]
    assert list_params["additionalProperties"] is False
