import uuid
from dataclasses import dataclass, field

from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from harness.agents import label

PER_VERSION = text("""
WITH per_run AS (
    SELECT r.eval_id, r.passed,
           EXTRACT(EPOCH FROM (ru.finished_at - ru.started_at)) AS seconds,
           (SELECT count(*) FROM steps s WHERE s.run_id = r.run_id AND s.kind = 'llm') AS turns,
           (SELECT coalesce(sum(s.tokens_in + s.tokens_out), 0)
              FROM steps s WHERE s.run_id = r.run_id) AS tokens
    FROM eval_results r JOIN runs ru ON ru.id = r.run_id
)
SELECT e.id, av.runtime, av.model, av.system_prompt, e.case_count,
       count(p.eval_id) AS done,
       count(*) FILTER (WHERE p.passed) AS passed,
       avg(p.turns) AS turns, avg(p.seconds) AS seconds, avg(p.tokens) AS tokens
FROM evals e
JOIN agent_versions av ON av.id = e.agent_version_id
LEFT JOIN per_run p ON p.eval_id = e.id
WHERE e.benchmark_id = :b
GROUP BY e.id, av.runtime, av.model, av.system_prompt, e.case_count
""")

LABELS = text("""
SELECT r.eval_id, r.failure_label, count(*)
FROM eval_results r JOIN evals e ON e.id = r.eval_id
WHERE e.benchmark_id = :b AND NOT r.passed
GROUP BY r.eval_id, r.failure_label
""")


# One agent version's row in a benchmark: pass rate, averages per case, and its failure-label mix.
@dataclass
class VersionScore:
    eval_id: uuid.UUID
    agent: str
    cases: int
    done: int
    passed: int
    avg_turns: float | None
    avg_seconds: float | None
    avg_tokens: float | None
    labels: dict[str, int] = field(default_factory=dict)


# Every version in a benchmark, best pass rate first; averages cover the cases finished so far.
async def compare(
    sessions: async_sessionmaker, benchmark_id: uuid.UUID
) -> list[VersionScore]:
    async with sessions() as session:
        rows = (await session.execute(PER_VERSION, {"b": benchmark_id})).all()
        mix = (await session.execute(LABELS, {"b": benchmark_id})).all()
    scores = {
        r.id: VersionScore(
            eval_id=r.id,
            agent=label(r.runtime, r.model, r.system_prompt),
            cases=r.case_count,
            done=r.done,
            passed=r.passed,
            avg_turns=_num(r.turns),
            avg_seconds=_num(r.seconds),
            avg_tokens=_num(r.tokens),
        )
        for r in rows
    }
    for eval_id, failure_label, count in mix:
        scores[eval_id].labels[failure_label] = count
    return sorted(scores.values(), key=lambda s: (-s.passed, s.agent))


# A Postgres numeric average as a float, keeping NULL (no finished cases yet) as None.
def _num(value) -> float | None:
    return None if value is None else float(value)
