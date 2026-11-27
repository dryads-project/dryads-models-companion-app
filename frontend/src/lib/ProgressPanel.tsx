import { type ReactNode, useEffect, useState } from 'react'

interface Props {
  title: string
  /** Completion in [0, 1]. */
  progress: number
  /** True until a worker has picked the job up; shows a moving bar instead of 0%. */
  waiting?: boolean
  /** ISO timestamp the run was created at; elapsed time counts from here. */
  startedAt?: string
  /** For jobs whose server progress arrives in a few large steps: how far past
   * the last reported value the bar may creep while waiting for the next one.
   * The shown value is then an estimate; it never runs backwards and never
   * reaches 100 % before the server says so. 0 (default) shows the server value. */
  estimateAhead?: number
  onCancel?: () => void
  /** Shown beneath the bar, e.g. a live preview of the work. */
  children?: ReactNode
}

function formatElapsed(totalSeconds: number): string {
  const seconds = Math.max(0, Math.floor(totalSeconds))
  const mm = String(Math.floor(seconds / 60)).padStart(2, '0')
  const ss = String(seconds % 60).padStart(2, '0')
  return `${mm}:${ss}`
}

/** Shared long-running-job progress display: one number, one bar, elapsed time.
 * Deliberately says nothing about internal pipeline stages. */
export default function ProgressPanel({
  title,
  progress,
  waiting,
  startedAt,
  estimateAhead = 0,
  onCancel,
  children,
}: Props) {
  const [origin] = useState(() => {
    const parsed = startedAt ? Date.parse(startedAt) : NaN
    return Number.isFinite(parsed) ? parsed : Date.now()
  })
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [])

  const reported = Math.min(1, Math.max(0, progress))
  const [shown, setShown] = useState(reported)
  useEffect(() => {
    if (waiting || estimateAhead <= 0) {
      setShown(reported)
      return
    }
    setShown((s) => Math.max(s, reported))
    // Ease toward (reported + estimateAhead), slowing as it gets closer, so the
    // bar keeps moving through a long stage without ever overtaking the next
    // real update by much.
    const ceiling = Math.min(0.97, reported + estimateAhead)
    const timer = window.setInterval(
      () => setShown((s) => Math.max(reported, s + Math.max(0, ceiling - s) * 0.012)),
      500,
    )
    return () => window.clearInterval(timer)
  }, [reported, waiting, estimateAhead])

  const percent = Math.round(shown * 100)
  const indeterminate = waiting === true || percent === 0

  return (
    <div className={`mx-auto w-full px-6 ${children ? 'max-w-3xl py-10' : 'max-w-xl py-20'}`}>
      <div className="rounded-plan border border-line bg-paper-raised px-8 py-7">
        <div className="flex items-end justify-between">
          <h2 className="plan-label">{title}</h2>
          <span className="font-mono text-3xl font-semibold leading-none tabular-nums">
            {indeterminate ? '—' : percent}
            <span className="ml-0.5 text-base font-normal text-ink-muted">%</span>
          </span>
        </div>

        <div
          role="progressbar"
          aria-label={title}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={indeterminate ? undefined : percent}
          className="progress-track mt-4"
        >
          <div
            className={indeterminate ? 'progress-fill progress-indeterminate' : 'progress-fill'}
            style={indeterminate ? undefined : { width: `${percent}%` }}
          />
        </div>
        {/* Survey-ruler ticks at the quarters. */}
        <div aria-hidden className="mt-1 flex justify-between font-mono text-[10px] text-ink-muted">
          <span>0</span>
          <span>25</span>
          <span>50</span>
          <span>75</span>
          <span>100</span>
        </div>

        <div className="mt-5 flex items-center justify-between">
          <span className="font-mono text-xs text-ink-muted tabular-nums">
            ELAPSED {formatElapsed((now - origin) / 1000)}
          </span>
          {onCancel && (
            <button
              onClick={onCancel}
              className="rounded-plan border border-line px-3 py-1 text-sm text-ink-muted transition-colors hover:border-danger hover:text-danger"
            >
              Cancel
            </button>
          )}
        </div>
      </div>
      {children}
    </div>
  )
}
