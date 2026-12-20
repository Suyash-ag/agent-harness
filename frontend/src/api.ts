export type RunSummary = {
  id: string
  task: string
  status: string
  model: string
  tokens: number
  started_at: string
  finished_at: string | null
}

export type Step = {
  seq: number
  turn: number
  kind: 'llm' | 'tool' | 'guard'
  input: Record<string, unknown> | null
  output: Record<string, unknown> | null
  error_kind: string | null
  latency_ms: number
  tokens_in: number | null
  tokens_out: number | null
}

export type Score = { scorer: string; passed: boolean; detail: string }

export type EvalResult = {
  eval_id: string
  case_id: string
  run_id: string
  passed: boolean
  scores: Score[]
  failure_label: string | null
  failure_step: number | null
  failure_detail: string | null
}

export type RunDetail = RunSummary & {
  max_steps: number
  final_answer: string | null
  error: string | null
  steps: Step[]
  eval_result: EvalResult | null
}

export type EvalSummary = {
  id: string
  dataset: string
  model: string
  judge_model: string | null
  case_count: number
  passed: number | null
  started_at: string
  finished_at: string | null
}

export type EvalDetail = EvalSummary & { results: EvalResult[] }

// GETs a JSON endpoint and throws with the server's message when the response isn't OK.
export async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(path)
  if (!response.ok) throw new Error(`${response.status}: ${await response.text()}`)
  return response.json() as Promise<T>
}

// Records a human approval for a paused run.
export async function approveRun(id: string): Promise<void> {
  const response = await fetch(`/api/runs/${id}/approve`, { method: 'POST' })
  if (!response.ok) throw new Error(`${response.status}: ${await response.text()}`)
}
