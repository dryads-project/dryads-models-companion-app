import { useQuery, useQueryClient } from '@tanstack/react-query'
import { lazy, Suspense, useEffect, useState } from 'react'
import { Navigate, NavLink, Route, Routes } from 'react-router-dom'
import { api, setToken, UNAUTHORIZED_EVENT } from './lib/api'

// Workspaces are split into their own chunks: MapLibre alone is most of the
// bundle, and Analyze (the usual landing route) does not need it up front.
const Analyze = lazy(() => import('./workspaces/Analyze'))
const Monitor = lazy(() => import('./workspaces/Monitor'))
const Simulate = lazy(() => import('./workspaces/Simulate'))
const Models = lazy(() => import('./workspaces/Models'))
const Jobs = lazy(() => import('./workspaces/Jobs'))

const workspaces = [
  { path: '/analyze', label: 'Analyze' },
  { path: '/monitor', label: 'Monitor' },
  { path: '/simulate', label: 'Simulate' },
]

const library = [
  { path: '/models', label: 'Models' },
  { path: '/jobs', label: 'Jobs' },
]

const navClass = ({ isActive }: { isActive: boolean }): string =>
  isActive
    ? 'border-b-2 border-leaf pb-0.5 text-white'
    : 'border-b-2 border-transparent pb-0.5 text-canopy-ink/70 transition-colors hover:text-white'

function TokenBar({ onSaved }: { onSaved: () => void }) {
  const [value, setValue] = useState('')
  return (
    <form
      className="flex items-center gap-3 border-b border-line bg-paper-raised px-5 py-2"
      onSubmit={(e) => {
        e.preventDefault()
        setToken(value)
        onSaved()
      }}
    >
      <span className="plan-label text-danger!">Token required</span>
      <input
        type="password"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder="Access token"
        aria-label="Access token"
        className="w-72 rounded-plan border border-line bg-paper px-2 py-1 font-mono text-sm"
      />
      <button
        type="submit"
        className="rounded-plan bg-accent px-3 py-1 text-sm text-white hover:bg-accent-deep"
      >
        Save
      </button>
    </form>
  )
}

export default function App() {
  const queryClient = useQueryClient()
  const health = useQuery({ queryKey: ['health'], queryFn: api.health, refetchInterval: 30_000 })
  const [needToken, setNeedToken] = useState(false)

  useEffect(() => {
    const handler = () => setNeedToken(true)
    window.addEventListener(UNAUTHORIZED_EVENT, handler)
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, handler)
  }, [])

  const online = health.data?.database === 'up'
  const checking = health.isLoading

  return (
    <div className="flex h-screen flex-col">
      <header className="flex shrink-0 items-center gap-8 bg-canopy px-5 py-3 text-canopy-ink">
        <span className="flex items-baseline gap-2 whitespace-nowrap font-mono text-sm">
          <span className="font-semibold tracking-[0.3em]">DRYADS</span>
          <span className="tracking-[0.14em] text-leaf">COMPANION APP</span>
        </span>
        <nav aria-label="Workspaces" className="flex gap-5 text-sm">
          {workspaces.map((w) => (
            <NavLink key={w.path} to={w.path} className={navClass}>
              {w.label}
            </NavLink>
          ))}
          <span aria-hidden className="border-l border-canopy-ink/25" />
          {library.map((w) => (
            <NavLink key={w.path} to={w.path} className={navClass}>
              {w.label}
            </NavLink>
          ))}
        </nav>
        <span
          role="status"
          className="ml-auto flex items-center gap-2 font-mono text-xs text-canopy-ink/80"
        >
          <span
            aria-hidden
            className={checking ? 'text-canopy-ink/50' : online ? 'text-leaf' : 'text-red-300'}
          >
            ●
          </span>
          {checking ? 'connecting' : online ? 'online' : 'offline'}
        </span>
      </header>

      {needToken && (
        <TokenBar
          onSaved={() => {
            setNeedToken(false)
            void queryClient.invalidateQueries()
          }}
        />
      )}

      <main className="flex min-h-0 flex-1 flex-col overflow-auto">
        <Suspense fallback={<p className="px-6 py-10 text-sm text-ink-muted">Loading…</p>}>
          <Routes>
            <Route path="/" element={<Navigate to="/analyze" replace />} />
            <Route path="/analyze" element={<Analyze />} />
            <Route path="/monitor" element={<Monitor />} />
            <Route path="/simulate" element={<Simulate />} />
            <Route path="/models" element={<Models />} />
            <Route path="/jobs" element={<Jobs />} />
            <Route path="*" element={<Navigate to="/analyze" replace />} />
          </Routes>
        </Suspense>
      </main>
    </div>
  )
}
