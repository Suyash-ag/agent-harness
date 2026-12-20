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
cd backend
uv run alembic upgrade head
uv run harness run "what is 17*23 + 4"
```

Every run and step is saved in Postgres (`runs`, `steps` tables). A run that was killed, or that stopped to wait for approval, continues with `uv run harness resume <run_id>` (add `--approve` to let a waiting dangerous tool run).

Score the agent on the 24-case GitHub dataset: `uv run harness eval --dataset github_v1` (add `--case <id>` to run one case, `--judge llama3.2:3b` for an advisory LLM judge).

Plan: [docs/plan.html](docs/plan.html) · Architecture: [docs/architecture.html](docs/architecture.html)
