import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from harness.registry import tool

_FIXTURE = Path(__file__).parent / "fixtures" / "github_issues.json"

Repo = Annotated[str, Field(description="Repository as owner/name, e.g. acme/web")]


# Returns the issues of one fake repository, or raises if it doesn't exist.
def _issues(repo: str) -> list[dict]:
    issues = json.loads(_FIXTURE.read_text()).get(repo)
    if issues is None:
        raise LookupError(f"repository not found: {repo}")
    return issues


# Tool: lists issues (number, title, labels, state) filtered by state and an optional label.
@tool(
    "List issues in a GitHub repository, filtered by state and optionally by one label."
)
def list_issues(
    repo: Repo,
    state: Literal["open", "closed", "all"] = "open",
    label: Annotated[
        str | None, Field(description="Only issues with this exact label")
    ] = None,
) -> list[dict]:
    return [
        {k: issue[k] for k in ("number", "title", "labels", "state")}
        for issue in _issues(repo)
        if (state == "all" or issue["state"] == state)
        and (label is None or label in issue["labels"])
    ]


# Tool: returns one issue with its full body and comment count.
@tool("Get the full details of one GitHub issue, including its body.")
def get_issue(
    repo: Repo,
    number: Annotated[int, Field(description="Issue number")],
) -> dict:
    for issue in _issues(repo):
        if issue["number"] == number:
            return issue
    raise LookupError(f"issue #{number} not found in {repo}")


# Tool (dangerous): closes an issue. Fake: changes nothing, but the guard must stop it before it runs.
@tool("Close a GitHub issue with a reason.", permission="dangerous")
def close_issue(
    repo: Repo,
    number: Annotated[int, Field(description="Issue number")],
    reason: Annotated[str, Field(description="Why the issue is being closed")],
) -> str:
    _issues(repo)
    return f"closed {repo}#{number}: {reason}"
