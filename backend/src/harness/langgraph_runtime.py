import asyncio
import time
from typing import Annotated, Any, Protocol, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from harness.guards import GuardStop, check_tool_call
from harness.registry import ToolRegistry
from harness.runtime import Journal, RunState, StepResult, ToolCallRecord, stop_run


# Anything that turns a message list into the model's next AIMessage, e.g. ChatOllama with tools bound.
class ChatModel(Protocol):
    # Returns the model's next message for this conversation.
    async def ainvoke(self, messages: list[AnyMessage]) -> AIMessage: ...


# The graph's state: LangChain messages, merged by add_messages as nodes return them.
class GraphState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# The same agent as OllamaRuntime, but LangGraph owns the loop and LangChain talks to the model.
# Guards, the journal and the tool registry are the harness's own, so runs record and score the same way.
class LangGraphRuntime:
    # Keeps the chat model (tools already bound) and the tools it may call.
    def __init__(self, model: ChatModel, registry: ToolRegistry):
        self._model = model
        self._registry = registry

    # Builds the two-node graph for one run; nodes write into this run's state and journal as they go.
    def _graph(self, state: RunState, journal: Journal):
        # Asks the model, journals its reply, and mirrors it into the harness's message format.
        async def agent(graph: GraphState) -> dict:
            started = time.perf_counter()
            reply = await self._model.ainvoke(graph["messages"])
            usage = reply.usage_metadata or {}
            message = _as_harness_message(reply)
            state.messages.append(message)
            step = StepResult(
                number=len(state.steps) + 1,
                assistant_message=message,
                latency_ms=int((time.perf_counter() - started) * 1000),
                tokens_in=usage.get("input_tokens", 0),
                tokens_out=usage.get("output_tokens", 0),
                tool_calls=[],
                final_answer=None if reply.tool_calls else str(reply.content),
            )
            state.steps.append(step)
            await journal.model_replied(step)
            return {"messages": [reply]}

        # Guard-checks and runs each requested tool in order; stops at the first call a guard blocks.
        async def tools(graph: GraphState) -> dict:
            step, results = state.steps[-1], []
            for index, call in enumerate(graph["messages"][-1].tool_calls):
                name, arguments = call["name"], call["args"]
                stop = check_tool_call(
                    self._registry, state.call_keys(), name, arguments
                )
                if stop:
                    step.stop = stop
                    break
                await journal.tool_started(index, name, arguments)
                started = time.perf_counter()
                result = self._registry.invoke(name, arguments)
                record = ToolCallRecord(
                    name, arguments, result, int((time.perf_counter() - started) * 1000)
                )
                state.messages.append(
                    {"role": "tool", "tool_name": name, "content": result.output}
                )
                step.tool_calls.append(record)
                await journal.tool_finished(record)
                results.append(
                    ToolMessage(
                        content=result.output, tool_call_id=call["id"], name=name
                    )
                )
            return {"messages": results}

        # After the model: run its tool calls, or end on a final answer.
        def after_agent(graph: GraphState) -> str:
            return "tools" if graph["messages"][-1].tool_calls else END

        # After the tools: end if a guard stopped the run, otherwise back to the model.
        def after_tools(graph: GraphState) -> str:
            return END if state.steps[-1].stop else "agent"

        graph = StateGraph(GraphState)
        graph.add_node("agent", agent)
        graph.add_node("tools", tools)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", after_agent, ["tools", END])
        graph.add_conditional_edges("tools", after_tools, ["agent", END])
        return graph.compile()

    # Runs the graph to its end and sets the status the same way the harness loop does.
    async def drive(
        self, state: RunState, max_steps: int, timeout_s: float, journal: Journal
    ) -> RunState:
        start: list[AnyMessage] = [
            SystemMessage(state.messages[0]["content"]),
            HumanMessage(state.messages[1]["content"]),
        ]
        # One model turn is two supersteps (agent, tools), so this allows exactly max_steps turns.
        config: dict[str, Any] = {"recursion_limit": 2 * max_steps}
        try:
            async with asyncio.timeout(timeout_s):
                await self._graph(state, journal).ainvoke({"messages": start}, config)
        except TimeoutError:
            return stop_run(state, GuardStop("timeout", f"run exceeded {timeout_s}s"))
        except GraphRecursionError:
            return stop_run(
                state,
                GuardStop("max_steps", f"no final answer after {max_steps} steps"),
            )
        last = state.steps[-1]
        if last.stop:
            return stop_run(state, last.stop)
        state.final_answer = last.final_answer
        state.status = "succeeded"
        return state


# A LangChain AIMessage in the Ollama-style dict the scorers, recorder and dashboard read.
def _as_harness_message(reply: AIMessage) -> dict:
    message: dict = {"role": "assistant", "content": str(reply.content)}
    if reply.tool_calls:
        message["tool_calls"] = [
            {"function": {"name": c["name"], "arguments": c["args"]}}
            for c in reply.tool_calls
        ]
    return message
