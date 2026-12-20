import type { RunSummary } from '../api'
import { took, when } from '../format'
import { Status } from '../Status'
import { useJson } from '../useJson'

// Every run, newest first; click one to see its steps.
export function RunsPage() {
  const { data, error } = useJson<RunSummary[]>('/api/runs?limit=200')
  if (error) return <p className="error">{error}</p>
  if (!data) return <p>Loading…</p>
  return (
    <>
      <h1>Runs</h1>
      <table>
        <thead>
          <tr><th>Started</th><th>Status</th><th>Task</th><th>Model</th><th className="num">Tokens</th><th className="num">Time</th></tr>
        </thead>
        <tbody>
          {data.map((r) => (
            <tr key={r.id} className="link" onClick={() => (window.location.hash = `#/runs/${r.id}`)}>
              <td className="nowrap">{when(r.started_at)}</td>
              <td><Status status={r.status} /></td>
              <td><a href={`#/runs/${r.id}`}>{r.task}</a></td>
              <td>{r.model}</td>
              <td className="num">{r.tokens}</td>
              <td className="num">{took(r.started_at, r.finished_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}
