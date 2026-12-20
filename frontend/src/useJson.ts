import { useCallback, useEffect, useState } from 'react'
import { getJson } from './api'

// Loads a JSON endpoint when the path changes; returns the data, an error message, and a reload function.
export function useJson<T>(path: string) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [version, setVersion] = useState(0)
  useEffect(() => {
    let current = true
    getJson<T>(path)
      .then((d) => {
        if (!current) return
        setData(d)
        setError(null)
      })
      .catch((e: Error) => current && setError(e.message))
    return () => {
      current = false
    }
  }, [path, version])
  const reload = useCallback(() => setVersion((v) => v + 1), [])
  return { data, error, reload }
}
