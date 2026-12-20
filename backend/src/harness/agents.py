from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.ext.asyncio import async_sessionmaker

from harness.db import AgentVersion
from harness.recorder import CannotResume, ensure_agent_version
from harness.registry import ToolRegistry
from harness.runtime import SYSTEM_PROMPT, OllamaRuntime, Runtime
from harness.tools import default_registry

RuntimeName = Literal["ollama", "langgraph"]
RUNTIMES: tuple[RuntimeName, ...] = ("ollama", "langgraph")

PROMPTS = {
    "default": SYSTEM_PROMPT,
    "careful": SYSTEM_PROMPT
    + " Never guess a tool argument: if you don't know a value such as an issue number, "
    "look it up with a tool first. Before answering, check every number, count and item "
    "against the tool results, and include only the items that match the question.",
}


# Raised when an agent spec names an unknown runtime or prompt.
class BadAgentSpec(ValueError):
    pass


# Which agent to run, written as [runtime/]model[@prompt], e.g. "langgraph/qwen2.5:7b@careful".
@dataclass(frozen=True)
class AgentSpec:
    runtime: RuntimeName
    model: str
    prompt: str = "default"

    # Parses "[runtime/]model[@prompt]"; the runtime defaults to ollama and the prompt to default.
    @classmethod
    def parse(cls, text: str) -> "AgentSpec":
        runtime, _, rest = text.rpartition("/")
        model, _, prompt = rest.partition("@")
        runtime = runtime or "ollama"
        if runtime not in RUNTIMES:
            raise BadAgentSpec(
                f"unknown runtime {runtime!r}; use {' or '.join(RUNTIMES)}"
            )
        if not model:
            raise BadAgentSpec(f"no model in {text!r}")
        if (prompt or "default") not in PROMPTS:
            raise BadAgentSpec(
                f"unknown prompt {prompt!r}; use one of {', '.join(PROMPTS)}"
            )
        return cls(runtime, model, prompt or "default")

    # The prompt text this spec runs with.
    @property
    def system_prompt(self) -> str:
        return PROMPTS[self.prompt]

    # The spec written back in its short form, leaving out the defaults.
    def __str__(self) -> str:
        prefix = "" if self.runtime == "ollama" else f"{self.runtime}/"
        suffix = "" if self.prompt == "default" else f"@{self.prompt}"
        return f"{prefix}{self.model}{suffix}"


# The short label for a stored agent version, naming its prompt when it matches a known one.
def label(runtime: str, model: str, system_prompt: str) -> str:
    prompt = next(
        (name for name, text in PROMPTS.items() if text == system_prompt), "custom"
    )
    prefix = "" if runtime == "ollama" else f"{runtime}/"
    return f"{prefix}{model}{'' if prompt == 'default' else '@' + prompt}"


# Builds the runtime for a spec, plus a function that closes its HTTP connections.
def build_runtime(
    spec: AgentSpec, ollama_url: str, registry: ToolRegistry
) -> tuple[Runtime, Callable[[], Awaitable[None]]]:
    if spec.runtime == "langgraph":
        from langchain_ollama import ChatOllama

        from harness.langgraph_runtime import LangGraphRuntime

        chat = ChatOllama(model=spec.model, base_url=ollama_url, temperature=0)
        model = chat.bind_tools(registry.schemas())

        # ChatOllama has no close method; its HTTP client is released with it.
        async def close() -> None:
            return None

        return LangGraphRuntime(model, registry), close
    from harness.ollama import OllamaClient

    client = OllamaClient(base_url=ollama_url, model=spec.model)
    return OllamaRuntime(client, registry), client.aclose


# A ready-to-run agent: its spec, runtime, agent_versions id, and how to close its connections.
@dataclass
class Agent:
    spec: AgentSpec
    runtime: Runtime
    version_id: int
    close: Callable[[], Awaitable[None]]


# Builds the agent for a spec and finds or creates its agent_versions row.
async def prepare_agent(
    sessions: async_sessionmaker, spec: AgentSpec, ollama_url: str
) -> Agent:
    registry = default_registry()
    runtime, close = build_runtime(spec, ollama_url, registry)
    version_id = await ensure_agent_version(
        sessions, spec.model, spec.system_prompt, registry.schemas(), spec.runtime
    )
    return Agent(spec, runtime, version_id, close)


# Rebuilds the agent a stored version describes; refuses if its prompt or tools no longer exist in this code.
async def agent_for_version(
    sessions: async_sessionmaker, version_id: int, ollama_url: str
) -> Agent:
    async with sessions() as session:
        row = await session.get(AgentVersion, version_id)
    if row is None:
        raise LookupError(f"no agent version {version_id}")
    try:
        spec = AgentSpec.parse(label(row.runtime, row.model, row.system_prompt))
    except BadAgentSpec as exc:
        raise CannotResume(
            f"agent version {version_id} uses a prompt this code doesn't have"
        ) from exc
    if row.tools != default_registry().schemas():
        raise CannotResume("tools changed since this agent version was recorded")
    return await prepare_agent(sessions, spec, ollama_url)
