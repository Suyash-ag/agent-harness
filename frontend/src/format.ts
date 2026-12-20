// A timestamp as local date and time, without seconds.
export function when(iso: string): string {
  return new Date(iso).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' })
}

// How long something took, from two timestamps.
export function took(start: string, end: string | null): string {
  if (!end) return '—'
  return `${((Date.parse(end) - Date.parse(start)) / 1000).toFixed(1)}s`
}
