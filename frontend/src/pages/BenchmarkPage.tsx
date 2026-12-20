import { useEffect } from 'react'
import type { BenchmarkDetail } from '../api'
import { when } from '../format'
import { useJson } from '../useJson'

// A number with fixed decimals, or a dash before any case has finished.
function fixed(value: number | null, digits: number): string {
  return value === null ? '—' : value.toFixed(digits)
}

// One benchmark: a row per agent with pass rate, averages and failure labels; refreshes while jobs run.
export function BenchmarkPage({ id }: { id: string }) {
  const { data, error, reload } = useJson<BenchmarkDetail>(`/api/benchmarks/${id}`)
  const running = data !== null && data.jobs_done < data.jobs_total
  useEffect(() => {
    if (!running) return
    const timer = setInterval(reload, 3000)
    return () => clearInterval(timer)
  }, [running, reload])
  if (error) return <p className="error">{error}</p>
  if (!data) return <p>Loading…</p>
  const best = Math.max(...data.rows.map((r) => r.passed))
  return (
    <>
      <h1>{data.dataset} · {data.agents} agents</h1>
      <p className="muted">
        {when(data.created_at)} · {data.jobs_done}/{data.jobs_total} jobs done{running && ' · refreshing every 3s'}
      </p>
      <table>
        <thead>
          <tr>
            <th>Agent</th><th className="num">Passed</th><th className="num">Avg turns</th>
            <th className="num">Avg secs</th><th className="num">Avg tokens</th><th>Failures</th>
          </tr>
        </thead>
        <tbody>
          {data.rows.map((r) => (
            <tr key={r.eval_id} className={`link ${r.passed === best && !running ? 'best' : ''}`} onClick={() => (window.location.hash = `#/evals/${r.eval_id}`)}>
              <td><a href={`#/evals/${r.eval_id}`}>{r.agent}</a></td>
              <td className="num">
                {r.passed}/{r.cases} <b>{Math.round((100 * r.passed) / r.cases)}%</b>
                {r.done < r.cases && <span className="muted"> ({r.done} run)</span>}
              </td>
              <td className="num">{fixed(r.avg_turns, 1)}</td>
              <td className="num">{fixed(r.avg_seconds, 1)}</td>
              <td className="num">{fixed(r.avg_tokens, 0)}</td>
              <td>
                {Object.entries(r.labels).sort((a, b) => b[1] - a[1]).map(([label, n]) => (
                  <span className="chip" key={label}>{label} {n}</span>
                ))}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}
