import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import { classColor } from '../lib/palette'

import { MONITOR_JOB_KEY as ACTIVE_JOB_KEY } from '../lib/useStoredId'

interface WsDetection {
  class_id: number
  class_name: string
  confidence: number
  x1: number
  y1: number
  x2: number
  y2: number
}

interface FrameEvent {
  jpeg: string
  state: string
  detections: WsDetection[]
  t: string
}

interface LogLine {
  t: string
  message: string
}

const STATE_STYLE: Record<string, string> = {
  IDLE: 'bg-paper-raised text-ink-muted border-line',
  SUSPECT: 'bg-warn/15 text-warn border-warn',
  CONFIRMED: 'bg-danger/15 text-danger border-danger',
}

export default function Monitor() {
  const [jobId, setJobId] = useState<string | null>(() => localStorage.getItem(ACTIVE_JOB_KEY))

  const start = (id: string) => {
    localStorage.setItem(ACTIVE_JOB_KEY, id)
    setJobId(id)
  }
  const clear = () => {
    localStorage.removeItem(ACTIVE_JOB_KEY)
    setJobId(null)
  }

  return jobId ? <LiveMonitor jobId={jobId} onDetach={clear} /> : <StartMonitor onStarted={start} />
}

function StartMonitor({ onStarted }: { onStarted: (jobId: string) => void }) {
  const models = useQuery({ queryKey: ['models'], queryFn: api.models })
  const detectModels = (models.data ?? []).filter((m) => m.task === 'detect')
  const [url, setUrl] = useState('rtsp://')
  const [name, setName] = useState('')
  const [modelId, setModelId] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!modelId && detectModels.length > 0) setModelId(detectModels[0].id)
  }, [modelId, detectModels])

  const start = async () => {
    setBusy(true)
    setError(null)
    try {
      const source = await api.registerStream(url.trim(), name.trim() || undefined)
      const job = await api.createJob(modelId, source.id)
      onStarted(job.id)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setBusy(false)
    }
  }

  // Matches what the API accepts: rtsp:// or rtmp://.
  const valid = /^(rtsp|rtmp):\/\/.+/i.test(url.trim()) && modelId !== ''

  return (
    <div className="mx-auto w-full max-w-2xl px-6 py-10">
      <section aria-label="Stream">
        <h2 className="plan-label mb-2">01 · Stream</h2>
        <input
          type="text"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          placeholder="rtsp://camera.example:8554/live"
          aria-label="RTSP URL"
          className="w-full rounded-plan border border-line bg-paper-raised px-3 py-2 font-mono text-sm"
        />
        <input
          type="text"
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="Name (optional)"
          aria-label="Stream name"
          className="mt-2 w-full rounded-plan border border-line bg-paper-raised px-3 py-2 text-sm"
        />
        <p className="mt-2 text-xs text-ink-muted">
          Cameras can also publish into the bundled MediaMTX relay at{' '}
          <code className="font-mono">rtsp://&lt;host&gt;:8554/&lt;path&gt;</code>.
        </p>
      </section>

      <section aria-label="Model" className="mt-8">
        <h2 className="plan-label mb-2">02 · Model</h2>
        {detectModels.length === 0 ? (
          <p className="rounded-plan border border-line bg-paper-raised px-4 py-3 text-sm text-ink-muted">
            No detection models registered.
          </p>
        ) : (
          <select
            value={modelId}
            onChange={(e) => setModelId(e.target.value)}
            className="w-full rounded-plan border border-line bg-paper-raised px-3 py-2 text-sm"
          >
            {detectModels.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name} · {m.version}
              </option>
            ))}
          </select>
        )}
      </section>

      <section aria-label="Start" className="mt-8">
        <h2 className="plan-label mb-2">03 · Monitor</h2>
        <button
          disabled={!valid || busy}
          onClick={() => void start()}
          className="rounded-plan bg-accent px-6 py-2 text-sm font-medium text-white transition-colors hover:bg-accent-deep disabled:cursor-not-allowed disabled:bg-line disabled:text-ink-muted"
        >
          {busy ? 'Starting…' : 'Start monitoring'}
        </button>
        {error && <p className="mt-3 text-sm text-danger">{error}</p>}
      </section>
    </div>
  )
}

function LiveMonitor({ jobId, onDetach }: { jobId: string; onDetach: () => void }) {
  const queryClient = useQueryClient()
  const job = useQuery({
    queryKey: ['job', jobId],
    queryFn: () => api.job(jobId),
    retry: false,
    refetchInterval: (query) => {
      if (query.state.error) return false
      const status = query.state.data?.status
      return status === 'queued' || status === 'running' || status === undefined ? 3000 : false
    },
  })
  const live = !job.error && (job.data === undefined || ['queued', 'running'].includes(job.data.status))
  const assets = useQuery({
    queryKey: ['assets', jobId],
    queryFn: () => api.assets(jobId),
    refetchInterval: live ? 10_000 : false,
    retry: false,
  })

  const [frame, setFrame] = useState<FrameEvent | null>(null)
  const [state, setState] = useState('IDLE')
  const [logs, setLogs] = useState<LogLine[]>([])
  const [connected, setConnected] = useState(false)

  // The relay socket drops on proxy restarts and network blips; reconnect with
  // backoff for as long as the job is live.
  useEffect(() => {
    if (!live) return
    let socket: WebSocket | null = null
    let retryTimer: number | undefined
    let attempts = 0
    let disposed = false

    const connect = () => {
      socket = new WebSocket(api.jobEventsUrl(jobId))
      socket.onopen = () => {
        attempts = 0
        setConnected(true)
      }
      socket.onmessage = (event) => {
        let message: Record<string, unknown>
        try {
          message = JSON.parse(event.data as string) as Record<string, unknown>
        } catch {
          return
        }
        if (message.type === 'frame') {
          setFrame(message as unknown as FrameEvent)
          setState(String(message.state))
        } else if (message.type === 'state') {
          setState(String(message.state))
          void queryClient.invalidateQueries({ queryKey: ['assets', jobId] })
        } else if (message.type === 'log') {
          setLogs((prev) => [
            ...prev.slice(-49),
            { t: String(message.t ?? ''), message: String(message.message) },
          ])
          // Clip uploads and the end of the stream are announced in the log.
          void queryClient.invalidateQueries({ queryKey: ['assets', jobId] })
          void queryClient.invalidateQueries({ queryKey: ['job', jobId] })
        }
      }
      socket.onclose = () => {
        setConnected(false)
        if (disposed) return
        attempts += 1
        retryTimer = window.setTimeout(connect, Math.min(1000 * 2 ** attempts, 15_000))
      }
    }
    connect()

    return () => {
      disposed = true
      window.clearTimeout(retryTimer)
      socket?.close()
    }
  }, [jobId, live, queryClient])

  // Keep the newest log line in view.
  const logRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight })
  }, [logs])

  const stop = async () => {
    try {
      await api.deleteJob(jobId)
    } catch {
      // already gone is fine
    }
    onDetach()
  }

  const status = job.error ? 'missing' : (job.data?.status ?? '…')
  const finished = status !== 'running' && status !== 'queued' && status !== '…'
  const clips = (assets.data ?? []).filter((a) => a.kind === 'confirmation_clip')

  return (
    <div className="flex min-h-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col p-5">
        <div className="mb-3 flex items-center gap-3">
          <span
            className={`rounded-plan border px-3 py-1 font-mono text-sm font-semibold ${STATE_STYLE[state] ?? STATE_STYLE.IDLE}`}
          >
            {state}
          </span>
          <span className="font-mono text-xs text-ink-muted">
            job {jobId.slice(0, 8)} · {status}
          </span>
          <div className="ml-auto flex gap-2">
            <button
              onClick={onDetach}
              className="rounded-plan border border-line px-3 py-1 text-sm text-ink-muted transition-colors hover:text-ink"
            >
              Detach
            </button>
            <button
              onClick={() => void stop()}
              className="rounded-plan bg-danger px-3 py-1 text-sm text-white transition-colors hover:bg-danger/80"
            >
              {finished ? 'Clear' : 'Stop'}
            </button>
          </div>
        </div>

        {frame ? (
          <img
            src={`data:image/jpeg;base64,${frame.jpeg}`}
            alt={`Live annotated stream, state ${state}`}
            className="max-h-[65vh] max-w-full self-center border border-line"
          />
        ) : (
          <p className="py-16 text-center text-sm text-ink-muted">
            {finished
              ? job.data?.error
                ? `Stream failed: ${job.data.error}`
                : 'Stream ended.'
              : connected
                ? 'Waiting for the first frame…'
                : 'Connecting…'}
          </p>
        )}

        {clips.length > 0 && (
          <section aria-label="Confirmation clips" className="mt-6">
            <h2 className="plan-label mb-2">Confirmation clips</h2>
            <div className="flex flex-wrap gap-3">
              {clips.map((clip) => (
                <video
                  key={clip.id}
                  src={clip.url}
                  controls
                  preload="metadata"
                  className="max-h-48 rounded-plan border border-line"
                />
              ))}
            </div>
          </section>
        )}
      </div>

      <aside className="flex w-80 shrink-0 flex-col border-l border-line bg-paper-raised">
        <h2 className="plan-label border-b border-line px-4 py-2">Live detections</h2>
        <ul className="max-h-[40%] shrink-0 divide-y divide-line overflow-auto">
          {(frame?.detections ?? []).map((d, i) => (
            <li key={i} className="flex items-center gap-3 px-4 py-2">
              <span
                aria-hidden
                className="h-3 w-3 shrink-0 rounded-plan border border-ink/30"
                style={{ background: classColor(d.class_id) }}
              />
              <span className="flex-1 text-sm">{d.class_name}</span>
              <span className="font-mono text-sm">{d.confidence.toFixed(2)}</span>
            </li>
          ))}
          {(frame?.detections ?? []).length === 0 && (
            <li className="px-4 py-3 text-sm text-ink-muted">No live detections.</li>
          )}
        </ul>
        <h2 className="plan-label border-y border-line px-4 py-2">Log</h2>
        <div
          ref={logRef}
          className="min-h-0 flex-1 overflow-auto px-4 py-2 font-mono text-[11px] leading-5 text-ink-muted"
        >
          {logs.map((line, i) => (
            <p key={i}>
              <span className="text-ink-muted/70">{line.t.slice(11, 19)}</span> {line.message}
            </p>
          ))}
        </div>
      </aside>
    </div>
  )
}
