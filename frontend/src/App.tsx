import { useEffect, useState } from 'react'
import { BenchmarkPage } from './pages/BenchmarkPage'
import { BenchmarksPage } from './pages/BenchmarksPage'
import { EvalPage } from './pages/EvalPage'
import { EvalsPage } from './pages/EvalsPage'
import { RunPage } from './pages/RunPage'
import { RunsPage } from './pages/RunsPage'

// The current URL hash (#/runs/<id>), updated whenever it changes.
function useHash(): string {
  const [hash, setHash] = useState(window.location.hash)
  useEffect(() => {
    const update = () => setHash(window.location.hash)
    window.addEventListener('hashchange', update)
    return () => window.removeEventListener('hashchange', update)
  }, [])
  return hash
}

// Picks the page from the hash: #/runs, #/evals and #/benchmarks, each with an optional /<id>.
function Page({ hash }: { hash: string }) {
  const [, section, id] = hash.replace(/^#/, '').split('/')
  if (section === 'runs' && id) return <RunPage id={id} />
  if (section === 'evals' && id) return <EvalPage id={id} />
  if (section === 'evals') return <EvalsPage />
  if (section === 'benchmarks' && id) return <BenchmarkPage id={id} />
  if (section === 'benchmarks') return <BenchmarksPage />
  return <RunsPage />
}

// The app shell: a top bar with the three lists, and the current page below.
export default function App() {
  const hash = useHash()
  const current = hash.split('/')[1] || 'runs'
  return (
    <>
      <header>
        <strong>Agent Harness</strong>
        {(['runs', 'evals', 'benchmarks'] as const).map((section) => (
          <a key={section} href={`#/${section}`} className={current === section ? 'active' : ''}>
            {section[0].toUpperCase() + section.slice(1)}
          </a>
        ))}
      </header>
      <main>
        <Page hash={hash} />
      </main>
    </>
  )
}
