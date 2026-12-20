import type { EvalSummary } from '../api'
import { took, when } from '../format'
import { useJson } from '../useJson'

// Every eval, newest first, with its pass rate.
export function EvalsPage() {
  const { data, error } = useJson<EvalSummary[]>('/api/evals')
  if (error) return <p className="error">{error}</p>
  if (!data) return <p>Loading…</p>
  if (!data.length) return <p>No evals yet. Run <code>uv run harness eval</code>.</p>
  return (
    <>
      <h1>Evals</h1>
      <table>
        <thead>
          <tr><th>Started</th><th>Dataset</th><th>Model</th><th>Judge</th><th className="num">Passed</th><th className="num">Time</th></tr>
        </thead>
        <tbody>
          {data.map((e) => (
            <tr key={e.id} className="link" onClick={() => (window.location.hash = `#/evals/${e.id}`)}>
              <td className="nowrap">{when(e.started_at)}</td>
              <td><a href={`#/evals/${e.id}`}>{e.dataset}</a></td>
              <td>{e.model}</td>
              <td>{e.judge_model ?? '—'}</td>
              <td className="num">{e.passed === null ? 'running' : `${e.passed}/${e.case_count}`}</td>
              <td className="num">{took(e.started_at, e.finished_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}
