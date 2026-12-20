// A run status as a coloured pill.
export function Status({ status }: { status: string }) {
  return <span className={`pill ${status}`}>{status}</span>
}
