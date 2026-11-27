import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, type Job } from '../lib/api'
import { ANALYZE_JOB_KEY, MONITOR_JOB_KEY, SIMULATION_KEY } from '../lib/useStoredId'

type Kind = 'analysis' | 'monitor' | 'simulation'

const KIND_OF: Record<string, Kind> = {
  upload: 'analysis',
  stream: 'monitor',
  simulation: 'simulation',
}

const STATUS_STYLE: Record<Job['status'], string> = {
  queued: 'border-line text-ink-muted',
  running: 'border-accent/50 bg-accent/10 text-accent-deep',
  completed: 'border-ok/50 bg-ok/10 text-ok',
  failed: 'border-danger/50 bg-danger/10 text-danger',
  cancelled: 'border-line text-ink-muted',
}

const STATUS_FILTERS = ['all', 'running', 'completed', 'failed'] as const

function formatWhen(iso: string): string {
  const date = new Date(iso)
  return Number.isNaN(date.getTime())
    ? '—'
    : date.toLocaleString(undefined, {
        year: 'numeric',
        month: 'short',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
      })
}

function formatDuration(job: Job): string {
  if (!job.started_at) return '—'
  const end = job.finished_at ? Date.parse(job.finished_at) : Date.now()
  const seconds = Math.max(0, Math.round((end - Date.parse(job.started_at)) / 1000))
  if (seconds < 60) return `${seconds} s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ${seconds % 60} s`
  return `${Math.floor(seconds / 3600)} h ${Math.floor((seconds % 3600) / 60)} min`
}

export default function Jobs() {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const jobs = useQuery({
    queryKey: ['jobs'],
    queryFn: api.jobs,
    // Poll only while something is still moving.
    refetchInterval: (query) =>
      (query.state.data ?? []).some((j) => j.status === 'queued' || j.status === 'running')
        ? 3000
        : false,
  })
  const [filter, setFilter] = useState<(typeof STATUS_FILTERS)[number]>('all')
  const [confirming, setConfirming] = useState<string | null>(null)
  const [expanded, setExpanded] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)

  const rows = useMemo(
    () =>
      (jobs.data ?? []).filter((j) =>
        filter === 'all'
          ? true
          : filter === 'running'
            ? j.status === 'running' || j.status === 'queued'
            : j.status === filter,
      ),
    [jobs.data, filter],
  )

  const open = (job: Job, kind: Kind) => {
    if (kind === 'simulation') {
      if (!job.simulation_id) return
      sessionStorage.setItem(SIMULATION_KEY, job.simulation_id)
      navigate('/simulate')
    } else if (kind === 'monitor') {
      localStorage.setItem(MONITOR_JOB_KEY, job.id)
      navigate('/monitor')
    } else {
      sessionStorage.setItem(ANALYZE_JOB_KEY, job.id)
      navigate('/analyze')
    }
  }

  const remove = async (job: Job) => {
    setActionError(null)
    try {
      await api.deleteJob(job.id)
      setConfirming(null)
      await queryClient.invalidateQueries({ queryKey: ['jobs'] })
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err))
    }
  }

  const th = 'plan-label px-3 py-2 text-left font-normal text-[10px]!'
  const td = 'px-3 py-2 align-top'

  return (
    <div className="mx-auto w-full max-w-6xl px-6 py-8">
      <div className="mb-5 flex items-end justify-between gap-4">
        <div>
          <h1 className="text-lg font-semibold">Jobs</h1>
          <p className="mt-1 text-sm text-ink-muted">
            Every analysis, live monitor and simulation run on this server, newest first.
          </p>
        </div>
        <div className="flex rounded-plan border border-line" role="tablist" aria-label="Status">
          {STATUS_FILTERS.map((f) => (
            <button
              key={f}
              role="tab"
              aria-selected={filter === f}
              onClick={() => setFilter(f)}
              className={`px-3 py-1 font-mono text-xs uppercase transition-colors ${
                filter === f ? 'bg-accent text-white' : 'text-ink-muted hover:text-ink'
              }`}
            >
              {f}
            </button>
          ))}
        </div>
      </div>

      {actionError && (
        <p role="alert" className="mb-3 text-sm text-danger">
          {actionError}
        </p>
      )}

      {jobs.isLoading ? (
        <p className="text-sm text-ink-muted">Loading jobs…</p>
      ) : jobs.isError ? (
        <p role="alert" className="text-sm text-danger">
          Could not load jobs: {jobs.error.message}
        </p>
      ) : rows.length === 0 ? (
        <p className="rounded-plan border border-line bg-paper-raised px-5 py-6 text-sm text-ink-muted">
          {filter === 'all' ? 'Nothing has been run yet.' : `No ${filter} jobs.`}
        </p>
      ) : (
        <div className="overflow-x-auto rounded-plan border border-line bg-paper-raised">
          <table className="w-full border-collapse text-sm">
            <thead className="border-b border-line bg-paper">
              <tr>
                <th className={th}>Started</th>
                <th className={th}>Type</th>
                <th className={th}>Model</th>
                <th className={th}>Source</th>
                <th className={th}>Status</th>
                <th className={th}>Took</th>
                <th className={`${th} text-right!`}>Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {rows.map((job) => {
                const kind = KIND_OF[job.source_kind ?? 'upload'] ?? 'analysis'
                const active = job.status === 'queued' || job.status === 'running'
                const canOpen =
                  kind === 'simulation'
                    ? Boolean(job.simulation_id)
                    : kind === 'monitor'
                      ? true
                      : job.status !== 'cancelled'
                return (
                  <tr key={job.id} className="hover:bg-paper/60">
                    <td className={`${td} whitespace-nowrap font-mono text-xs`}>
                      {formatWhen(job.created_at)}
                      <span className="block text-ink-muted">{job.id.slice(0, 8)}</span>
                    </td>
                    <td className={`${td} capitalize`}>{kind}</td>
                    <td className={`${td} font-mono text-xs`}>{job.model_id}</td>
                    <td className={`${td} max-w-56 truncate font-mono text-xs`} title={job.source_name ?? ''}>
                      {job.source_name ?? '—'}
                    </td>
                    <td className={td}>
                      <span
                        className={`inline-block rounded-plan border px-2 py-0.5 font-mono text-[11px] uppercase tracking-wider ${STATUS_STYLE[job.status]}`}
                      >
                        {job.status}
                        {job.status === 'running' && job.progress > 0
                          ? ` ${Math.round(job.progress * 100)}%`
                          : ''}
                      </span>
                      {job.error && (
                        <button
                          onClick={() => setExpanded(expanded === job.id ? null : job.id)}
                          aria-expanded={expanded === job.id}
                          className="ml-2 text-xs text-ink-muted underline decoration-dotted hover:text-ink"
                        >
                          {expanded === job.id ? 'hide error' : 'show error'}
                        </button>
                      )}
                      {expanded === job.id && job.error && (
                        <p className="mt-2 max-w-md break-words rounded-plan border border-line bg-paper px-2 py-1.5 font-mono text-xs">
                          {job.error}
                        </p>
                      )}
                    </td>
                    <td className={`${td} whitespace-nowrap font-mono text-xs`}>
                      {formatDuration(job)}
                    </td>
                    <td className={`${td} whitespace-nowrap text-right`}>
                      {confirming === job.id ? (
                        <>
                          <span className="mr-2 text-xs text-ink-muted">
                            {active ? 'Stop and delete?' : 'Delete results?'}
                          </span>
                          <button
                            onClick={() => void remove(job)}
                            className="rounded-plan bg-danger px-2.5 py-1 text-xs text-white hover:bg-danger/80"
                          >
                            Delete
                          </button>
                          <button
                            onClick={() => setConfirming(null)}
                            className="ml-1.5 rounded-plan border border-line px-2.5 py-1 text-xs text-ink-muted hover:text-ink"
                          >
                            Keep
                          </button>
                        </>
                      ) : (
                        <>
                          <button
                            onClick={() => open(job, kind)}
                            disabled={!canOpen}
                            className="rounded-plan border border-line px-2.5 py-1 text-xs transition-colors hover:border-accent hover:text-accent disabled:opacity-40"
                          >
                            Open
                          </button>
                          <button
                            onClick={() => setConfirming(job.id)}
                            className="ml-1.5 rounded-plan border border-line px-2.5 py-1 text-xs text-ink-muted transition-colors hover:border-danger hover:text-danger"
                          >
                            {active ? 'Stop' : 'Delete'}
                          </button>
                        </>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
