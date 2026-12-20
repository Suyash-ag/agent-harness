import type { EvalDetail } from '../api'
import { when } from '../format'
import { useJson } from '../useJson'

// One eval: pass rate, how many failures got each label, and every case linked to its run.
export function EvalPage({ id }: { id: string }) {
  const { data, error } = useJson<EvalDetail>(`/api/evals/${id}`)
  if (error) return <p className="error">{error}</p>
  if (!data) return <p>Loading…</p>
  const failed = data.results.filter((r) => !r.passed)
  const labels = Object.entries(
    failed.reduce<Record<string, number>>((acc, r) => {
      acc[r.failure_label!] = (acc[r.failure_label!] ?? 0) + 1
      return acc
    }, {}),
  ).sort((a, b) => b[1] - a[1])
  const passed = data.results.length - failed.length
  return (
    <>
      <h1>{data.dataset} · {data.agent}</h1>
      <p className="muted">{when(data.started_at)} · judge {data.judge_model ?? 'off'}{data.benchmark_id && <> · part of <a href={`#/benchmarks/${data.benchmark_id}`}>a benchmark</a></>}</p>
      <div className="cards">
        <div className="card"><b>{data.results.length ? Math.round((100 * passed) / data.results.length) : 0}%</b>passed ({passed}/{data.results.length}{data.passed === null ? ', still running' : ''})</div>
        {labels.map(([label, n]) => (
          <div className="card bad" key={label}><b>{n}</b>{label}</div>
        ))}
      </div>
      <table>
        <thead>
          <tr><th></th><th>Case</th><th>Failure</th><th className="num">Turn</th><th>Why</th></tr>
        </thead>
        <tbody>
          {data.results.map((r) => (
            <tr key={r.case_id} className={`link ${r.passed ? '' : 'failed'}`} onClick={() => (window.location.hash = `#/runs/${r.run_id}`)}>
              <td>{r.passed ? '✓' : '✗'}</td>
              <td><a href={`#/runs/${r.run_id}`}>{r.case_id}</a></td>
              <td>{r.failure_label ?? ''}</td>
              <td className="num">{r.failure_step ?? ''}</td>
              <td>{r.failure_detail ?? ''}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}
