import { useState } from 'react'
import { startBenchmark, type BenchmarkSummary } from '../api'
import { when } from '../format'
import { useJson } from '../useJson'

const EXAMPLE = ['qwen2.5:7b', 'llama3.2:3b', 'langgraph/qwen2.5:7b', 'qwen2.5:7b@careful'].join('\n')

// Every benchmark with its progress, and a form that queues a new one for the worker.
export function BenchmarksPage() {
  const { data, error } = useJson<BenchmarkSummary[]>('/api/benchmarks')
  const [dataset, setDataset] = useState('github_v1')
  const [agents, setAgents] = useState(EXAMPLE)
  const [problem, setProblem] = useState<string | null>(null)

  // Queues the benchmark and opens its compare page.
  async function start(event: React.FormEvent) {
    event.preventDefault()
    try {
      const created = await startBenchmark(dataset, agents.split('\n').map((a) => a.trim()).filter(Boolean))
      window.location.hash = `#/benchmarks/${created.id}`
    } catch (e) {
      setProblem((e as Error).message)
    }
  }

  return (
    <>
      <h1>Benchmarks</h1>
      <form className="new" onSubmit={start}>
        <label>Dataset <input value={dataset} onChange={(e) => setDataset(e.target.value)} /></label>
        <label>Agents, one per line: <code>[langgraph/]model[@careful]</code>
          <textarea rows={4} value={agents} onChange={(e) => setAgents(e.target.value)} />
        </label>
        <button type="submit">Queue benchmark</button>
        <span className="muted"> A worker (<code>harness worker</code>, or the compose worker) runs it.</span>
        {problem && <p className="error">{problem}</p>}
      </form>
      {error && <p className="error">{error}</p>}
      {data && (
        <table>
          <thead>
            <tr><th>Created</th><th>Dataset</th><th className="num">Agents</th><th className="num">Progress</th></tr>
          </thead>
          <tbody>
            {data.map((b) => (
              <tr key={b.id} className="link" onClick={() => (window.location.hash = `#/benchmarks/${b.id}`)}>
                <td className="nowrap">{when(b.created_at)}</td>
                <td><a href={`#/benchmarks/${b.id}`}>{b.dataset}</a></td>
                <td className="num">{b.agents}</td>
                <td className="num">{b.jobs_done}/{b.jobs_total}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  )
}
