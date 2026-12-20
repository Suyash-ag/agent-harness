import time
from dataclasses import dataclass

import httpx


# What we keep from one model call: the reply message, token counts and latency.
@dataclass
class ChatResponse:
    message: dict
    tokens_in: int
    tokens_out: int
    latency_ms: int


# Thin async client for Ollama's /api/chat endpoint.
class OllamaClient:
    # Opens one reusable HTTP connection pool with a hard timeout per request.
    def __init__(self, base_url: str, model: str, timeout_s: float = 120.0):
        self.model = model
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout_s)

    # Sends the full conversation plus tool definitions and returns the model's next message.
    # A JSON schema in output_schema forces the reply's content to be JSON matching it.
    async def chat(
        self, messages: list[dict], tools: list[dict], output_schema: dict | None = None
    ) -> ChatResponse:
        started = time.perf_counter()
        request = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {"temperature": 0},
        }
        if output_schema:
            request["format"] = output_schema
        resp = await self._http.post("/api/chat", json=request)
        resp.raise_for_status()
        body = resp.json()
        return ChatResponse(
            message=body["message"],
            tokens_in=body.get("prompt_eval_count", 0),
            tokens_out=body.get("eval_count", 0),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    # Closes the HTTP connection pool.
    async def aclose(self) -> None:
        await self._http.aclose()
