import { useEffect, useState } from 'react'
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

// Picks the page from the hash: #/runs, #/runs/<id>, #/evals, #/evals/<id>.
function Page({ hash }: { hash: string }) {
  const [, section, id] = hash.replace(/^#/, '').split('/')
  if (section === 'runs' && id) return <RunPage id={id} />
  if (section === 'evals' && id) return <EvalPage id={id} />
  if (section === 'evals') return <EvalsPage />
  return <RunsPage />
}

// The app shell: a top bar with the two lists, and the current page below.
export default function App() {
  const hash = useHash()
  return (
    <>
      <header>
        <strong>Agent Harness</strong>
        <a href="#/runs" className={hash.startsWith('#/evals') ? '' : 'active'}>Runs</a>
        <a href="#/evals" className={hash.startsWith('#/evals') ? 'active' : ''}>Evals</a>
      </header>
      <main>
        <Page hash={hash} />
      </main>
    </>
  )
}
