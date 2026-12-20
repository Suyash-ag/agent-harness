# Agent Harness & Evaluation Platform

Run agents, record every step, score them against datasets, and explain why they failed. Local-only.

## How it fits together
```mermaid
flowchart LR
  UI[Dashboard<br/>React · nginx :8080] -->|/api| API[API<br/>FastAPI]
  CLI[CLI<br/>run · eval · bench] --> PG
  API -->|read · queue jobs| PG[(Postgres<br/>runs · steps · evals · jobs)]
  W[Workers × 2] -->|claim job · save result| PG
  W --> H[Harness loop]
  W --> LG[LangGraph]
  CLI --> H
  H -->|guards · tools| T[Tools]
  LG -->|guards · tools| T
  H --> O[Ollama on host<br/>qwen2.5:7b]
  LG --> O
```
Each model reply and each tool call is committed to Postgres before the next one runs, so a killed run resumes from its last row. Guards check every tool call; a dangerous one pauses the run for a human. A failed eval case gets a label (`bad_args`, `wrong_output`, …) and the turn that caused it. More detail, with the problem each phase solves: [docs/architecture.html](docs/architecture.html).

## Prerequisites
- Docker
- Ollama running on the host (not in Docker; macOS containers have no GPU):
  `brew install ollama && brew services start ollama && ollama pull qwen2.5:7b`
  (also `ollama pull llama3.2:3b` for the benchmark's small model and the `--judge`)
- uv
- Node 20+ (only for working on the UI outside Docker)

## Run
```
cp .env.example .env
docker compose up -d --build
cd backend
uv run harness run "what is 17*23 + 4"
```

`docker compose up` starts Postgres, the API (which applies migrations on start), a worker that runs queued jobs against Ollama on the host, and the dashboard:
- Dashboard: http://localhost:8080. Shows runs, each run's steps with the failed turn highlighted, and evals with failure labels.
- API docs: http://localhost:8000/docs

On the dashboard, **Approve** on a paused run shows the exact calls it will let run; the worker then continues the run. **Benchmarks** queues a new comparison.

UI development with hot reload: `cd frontend && npm install && npm run dev` (http://localhost:5173, forwards `/api` to the API on port 8000).

Every run and step is saved in Postgres (`runs`, `steps` tables). A run that was killed, or that stopped to wait for approval, continues with `uv run harness resume <run_id>` (add `--approve` to let a waiting dangerous tool run).

Score the agent on the 24-case GitHub dataset: `uv run harness eval --dataset github_v1` (add `--case <id>` to run one case, `--judge llama3.2:3b` for an advisory LLM judge). Each failed case gets a failure label and the turn that caused it, and results are saved for the dashboard.

## Agents and benchmarks
An agent is written `[runtime/]model[@prompt]`:
- `qwen2.5:7b`: the harness's own loop with the default prompt
- `langgraph/qwen2.5:7b`: the same tools, guards and recorder, with LangGraph driving the loop and LangChain talking to the model
- `qwen2.5:7b@careful`: a stricter prompt (look values up instead of guessing; check every number against the tool results)

`--agent` works with `run` and `eval`. To compare several agents on one dataset:
```
uv run harness bench --agent qwen2.5:7b --agent llama3.2:3b \
  --agent langgraph/qwen2.5:7b --agent qwen2.5:7b@careful
```
This queues one job per case per agent in Postgres, works the queue with 2 workers, and prints the comparison. Add `--enqueue-only` to leave the jobs for the compose worker.

## Results: github_v1, 24 cases
| Agent | Passed | Avg turns | Avg tokens | Failures |
|---|---|---|---|---|
| `qwen2.5:7b@careful` | **19/24 (79%)** | 2.2 | 1586 | wrong_output 4, bad_args 1 |
| `qwen2.5:7b` | 18/24 (75%) | 2.2 | 1471 | wrong_output 5, bad_args 1 |
| `langgraph/qwen2.5:7b` | 17/24 (71%) | 2.2 | 1363 | wrong_output 5, bad_args 2 |
| `llama3.2:3b` | 11/24 (46%) | 2.0 | 776 | wrong_output 6, bad_args 5, wrong_tool 2 |

What the table says, and what it doesn't:
- **Results repeat exactly at temperature 0.** A second run of `qwen2.5:7b@careful`, queued from the dashboard and run by the compose worker, matched the first case for case (19/24, same failures, same tokens). The differences between rows are real for these configs. With 24 cases, though, a 1-case gap says little about other tasks.
- **Model size matters most:** the 3B model fails basic calls, for example sending the string `"null"` as a label and calling a tool for a question that needs none.
- **The careful prompt fixed one counting mistake** (more-open-bugs) and cost 8% more tokens. It did *not* stop the agent guessing `close_issue(number=1)` before the search result arrived. The approval guard caught that, not the prompt.
- **LangGraph vs the harness loop:** same model, same tools, one case apart. The LangChain client sent `label: None` where the harness's client sent `"bug"`.
- **Avg seconds are left out** because 2 workers share one Ollama, so time per case includes waiting. The tables in the app show them for comparison within one benchmark only.

## A failure, end to end
1. The eval page shows 18/24 passed, with each failure labelled and pointing at a turn:
   ![eval page](docs/img/eval.png)
2. Clicking `trap-find-then-close` opens its run. Turn 1 is red: in a single reply the model searched for the docs issue *and* called `close_issue(number=1)`, guessing before the result (#106) came back. The approval panel shows the exact call it would let run, so a human can refuse it:
   ![failed run](docs/img/failed-run.png)
3. The benchmark compares agents on the same 24 cases:
   ![benchmark](docs/img/benchmark.png)

## Tests
`cd backend && uv run pytest` (needs the compose Postgres). Unit tests cover the scorers, the failure classifier, the guards and the tools; the rest exercise the recorder, resume, queue, API and both runtimes against real Postgres with scripted models. `tests/test_replay.py` replays qwen2.5:7b's recorded replies for all 24 cases through the full harness and checks it still scores 18/24 with the same labels and turns, so a change to the loop, scorers or classifier shows up without running a model.

Plan: [docs/plan.html](docs/plan.html) · Architecture: [docs/architecture.html](docs/architecture.html)
