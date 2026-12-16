# Agent Harness & Evaluation Platform

Run agents, record every step, score them against datasets, and explain why they failed. Local-only.

## Prerequisites
- Docker
- Ollama running on the host (not in Docker; macOS containers have no GPU):
  `brew install ollama && brew services start ollama && ollama pull qwen2.5:7b`
- uv

## Run
```
cp .env.example .env
docker compose up -d
```

Plan: [docs/plan.html](docs/plan.html)
