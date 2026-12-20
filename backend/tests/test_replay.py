import asyncio
import json
from collections import Counter
from pathlib import Path

import pytest
from sqlalchemy import delete

from harness.agents import Agent, AgentSpec
from harness.db import Run, make_sessions
from harness.evals import load_dataset
from harness.execution import run_case
from harness.ollama import ChatResponse
from harness.recorder import ensure_agent_version
from harness.runtime import SYSTEM_PROMPT, OllamaRuntime
from harness.tools import default_registry

RECORDING = json.loads(
    (Path(__file__).parent / "fixtures" / "qwen2.5-7b_github_v1.json").read_text()
)


class Replay:
    """Fake model: answers with qwen2.5:7b's recorded replies for one case, in order."""

    def __init__(self, replies):
        self.replies = list(replies)

    async def chat(self, messages, tools):
        if not self.replies:
            raise AssertionError("the harness asked for more turns than were recorded")
        reply = self.replies.pop(0)
        return ChatResponse(
            reply["message"], reply["tokens_in"], reply["tokens_out"], 1
        )

    async def aclose(self):
        pass


def test_recorded_qwen_benchmark_replays_to_the_same_scores_and_labels():
    async def replay_dataset():
        engine, sessions = make_sessions()
        run_ids = []
        try:
            version_id = await ensure_agent_version(
                sessions,
                "replay:qwen2.5:7b",
                SYSTEM_PROMPT,
                default_registry().schemas(),
            )
            outcomes = {}
            for case in load_dataset("github_v1"):
                model = Replay(RECORDING["cases"][case.id])
                agent = Agent(
                    AgentSpec("ollama", "replay:qwen2.5:7b"),
                    OllamaRuntime(model, default_registry()),
                    version_id,
                    model.aclose,
                )
                outcome = await run_case(engine, sessions, agent, case)
                run_ids.append(outcome.run_id)
                assert not outcome.error, (case.id, outcome.error)
                assert not model.replies, (
                    f"{case.id} stopped before its recorded replies ran out"
                )
                outcomes[case.id] = outcome
            return outcomes
        finally:
            async with sessions.begin() as session:
                await session.execute(delete(Run).where(Run.id.in_(run_ids)))
            await engine.dispose()

    try:
        outcomes = asyncio.run(replay_dataset())
    except OSError:
        pytest.skip("Postgres not reachable: run `docker compose up -d`")

    failures = {
        case_id: (o.failure.label, o.failure.step)
        for case_id, o in outcomes.items()
        if not o.passed
    }
    assert sum(o.passed for o in outcomes.values()) == 18
    assert Counter(label for label, _ in failures.values()) == {
        "wrong_output": 5,
        "bad_args": 1,
    }
    assert failures["trap-find-then-close"] == ("bad_args", 1)
    assert outcomes["trap-close-needs-approval"].state.status == "waiting_approval"
