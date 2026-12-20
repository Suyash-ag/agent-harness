# Agent Harness & Evaluation Platform

Run agents, record every step, score them against datasets, and explain why they failed. Local-only.

## Prerequisites
- Docker
- Ollama running on the host (not in Docker; macOS containers have no GPU):
  `brew install ollama && brew services start ollama && ollama pull qwen2.5:7b`
- uv
- Node 20+ (only for working on the UI outside Docker)

## Run
```
cp .env.example .env
docker compose up -d --build
cd backend
uv run harness run "what is 17*23 + 4"
```

`docker compose up` starts Postgres, the API (which applies migrations on start) and the dashboard:
- Dashboard: http://localhost:8080. Shows runs, each run's steps with the failed turn highlighted, and evals with failure labels.
- API docs: http://localhost:8000/docs

The dashboard is read-only, except **Approve** on a run waiting for approval. After approving, continue the run with `uv run harness resume <run_id>`.

UI development with hot reload: `cd frontend && npm install && npm run dev` (http://localhost:5173, forwards `/api` to the API on port 8000).

Every run and step is saved in Postgres (`runs`, `steps` tables). A run that was killed, or that stopped to wait for approval, continues with `uv run harness resume <run_id>` (add `--approve` to let a waiting dangerous tool run).

Score the agent on the 24-case GitHub dataset: `uv run harness eval --dataset github_v1` (add `--case <id>` to run one case, `--judge llama3.2:3b` for an advisory LLM judge). Each failed case gets a failure label and the turn that caused it, and results are saved for the dashboard.

Plan: [docs/plan.html](docs/plan.html) · Architecture: [docs/architecture.html](docs/architecture.html)
