import { useState } from 'react'
import { approveRun, type RunDetail, type Step } from '../api'
import { took, when } from '../format'
import { Status } from '../Status'
import { useJson } from '../useJson'

// One-line summary of what a step did: the model's reply, a tool call and its result, or a guard event.
function describe(step: Step): string {
  if (step.kind === 'llm') {
    const calls = (step.output?.tool_calls as Call[] | undefined) ?? []
    if (calls.length) return 'asks for ' + calls.map((c) => `${c.function.name}(${JSON.stringify(c.function.arguments)})`).join(', ')
    return `answers: ${String(step.output?.content ?? '')}`
  }
  if (step.kind === 'tool') {
    const call = `${String(step.input?.name)}(${JSON.stringify(step.input?.arguments)})`
    if (step.output === null) return `${call} → started, never finished`
    return `${call} → ${String(step.output.output)}`
  }
  return `${String(step.output?.guard)}: ${String(step.output?.detail)}`
}

type Call = { function: { name: string; arguments: unknown } }

// The calls from the last model reply that never finished: what approving would let run.
function pendingCalls(runId: string, steps: Step[]): string[] {
  const reply = steps.findLast((s) => s.kind === 'llm')
  if (!reply) return []
  const done = new Set(
    steps
      .filter((s) => s.kind === 'tool' && s.output !== null)
      .map((s) => String(s.input?.key)),
  )
  const calls = (reply.output?.tool_calls as Call[] | undefined) ?? []
  return calls
    .filter((_, i) => !done.has(`${runId}:${reply.seq}:${i}`))
    .map((c) => `${c.function.name}(${JSON.stringify(c.function.arguments)})`)
}

// One run: its outcome, the failure label if an eval scored it, an approve button when paused, and every step.
export function RunPage({ id }: { id: string }) {
  const { data, error, reload } = useJson<RunDetail>(`/api/runs/${id}`)
  const [approval, setApproval] = useState<string | null>(null)
  if (error) return <p className="error">{error}</p>
  if (!data) return <p>Loading…</p>
  const result = data.eval_result
  const failedTurn = result && !result.passed ? result.failure_step : null
  const approved = data.steps.at(-1)?.output?.guard === 'approved'

  // Records the approval, then reloads so the new guard row shows.
  async function approve() {
    try {
      await approveRun(id)
      setApproval(null)
      reload()
    } catch (e) {
      setApproval((e as Error).message)
    }
  }

  return (
    <>
      <h1>{data.task}</h1>
      <p className="muted">
        <Status status={data.status} /> · {data.agent} · {data.tokens} tokens · {took(data.started_at, data.finished_at)} · {when(data.started_at)} · <code>{data.id}</code>
      </p>
      {result && !result.passed && (
        <div className="failure">
          <b>{result.failure_label}</b> at turn {result.failure_step}: {result.failure_detail}
          <div className="muted">eval case <a href={`#/evals/${result.eval_id}`}>{result.case_id}</a> · {result.scores.filter((s) => !s.passed).map((s) => `${s.scorer}: ${s.detail}`).join(' · ')}</div>
        </div>
      )}
      {result?.passed && <div className="passed">Passed eval case <a href={`#/evals/${result.eval_id}`}>{result.case_id}</a></div>}
      {data.status === 'waiting_approval' && (
        <div className="approve">
          {approved ? (
            <>Approved. A running worker continues it; without one, run <code>uv run harness resume {data.id}</code></>
          ) : (
            <>
              <button onClick={approve}>Approve</button> lets these calls run:
              {pendingCalls(data.id, data.steps).map((c) => <div key={c}><code>{c}</code></div>)}
            </>
          )}
          {approval && <span className="error"> {approval}</span>}
        </div>
      )}
      {data.final_answer && <p><b>Answer:</b> {data.final_answer}</p>}
      {data.error && <p className="error">{data.error}</p>}
      <table>
        <thead>
          <tr><th className="num">Turn</th><th>Kind</th><th>What happened</th><th className="num">ms</th><th className="num">Tokens</th></tr>
        </thead>
        <tbody>
          {data.steps.map((s) => (
            <tr key={s.seq} className={[s.turn === failedTurn ? 'failed' : '', s.error_kind ? 'tool-error' : '', s.kind].join(' ')}>
              <td className="num">{s.turn}</td>
              <td>{s.kind}</td>
              <td className="what">{describe(s)}{s.error_kind && <span className="tag">{s.error_kind}</span>}</td>
              <td className="num">{s.latency_ms}</td>
              <td className="num">{s.tokens_in === null ? '' : `${s.tokens_in}+${s.tokens_out}`}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}
