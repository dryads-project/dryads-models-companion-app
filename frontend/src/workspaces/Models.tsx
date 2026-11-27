import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { api, type ModelManifest, type ModelScan } from '../lib/api'
import { classColor } from '../lib/palette'

const TASK_LABEL: Record<ModelManifest['task'], string> = {
  detect: 'Detection',
  segment: 'Segmentation',
  simulate: 'Simulation',
}

function formatMetric(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'number') {
    return Number.isInteger(value) ? value.toLocaleString() : String(Number(value.toFixed(4)))
  }
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="plan-label text-[10px]!">{label}</dt>
      <dd className="mt-0.5 break-words text-sm">{children}</dd>
    </div>
  )
}

function ModelCard({ model }: { model: ModelManifest }) {
  const classes = Object.entries(model.classes ?? {})
  const metrics = Object.entries(model.metrics ?? {})
  return (
    <article className="flex flex-col rounded-plan border border-line bg-paper-raised">
      <header className="border-b border-line px-5 py-4">
        <div className="flex items-start justify-between gap-3">
          <h2 className="text-base font-semibold leading-snug">{model.name}</h2>
          <span className="shrink-0 rounded-plan border border-accent/40 bg-accent/10 px-2 py-0.5 font-mono text-[11px] uppercase tracking-wider text-accent-deep">
            {TASK_LABEL[model.task]}
          </span>
        </div>
        <p className="mt-1 font-mono text-xs text-ink-muted">
          {model.id} · v{model.version}
        </p>
        {model.description && <p className="mt-3 text-sm text-ink-muted">{model.description}</p>}
      </header>

      <dl className="grid grid-cols-2 gap-x-6 gap-y-4 px-5 py-4">
        <Field label="Authors">{model.authors.length > 0 ? model.authors.join(', ') : '—'}</Field>
        <Field label="Format">
          <span className="font-mono text-xs">
            {model.runtime.format} · {model.runtime.file}
          </span>
        </Field>
        {model.input && (
          <Field label="Input">
            <span className="font-mono text-xs">
              {model.input.width}×{model.input.height} {model.input.color}
            </span>
          </Field>
        )}
        {model.output && (
          <Field label="Decoder">
            <span className="font-mono text-xs">
              {model.output.decoder} · conf {model.output.nms.conf}
            </span>
          </Field>
        )}
        {model.simulation && (
          <Field label="Grid">
            <span className="font-mono text-xs">
              {(model.simulation.grid.area_m / 1000).toLocaleString()} km area ·{' '}
              {model.simulation.grid.fine_cell_m} m cells
            </span>
          </Field>
        )}
        <div className="col-span-2">
          <Field label="Citation">
            {model.citation ?? <span className="text-ink-muted">Not yet assigned</span>}
          </Field>
        </div>
      </dl>

      {classes.length > 0 && (
        <section className="border-t border-line px-5 py-4">
          <h3 className="plan-label mb-2 text-[10px]!">Classes</h3>
          <ul className="flex flex-wrap gap-2">
            {classes.map(([id, name]) => (
              <li
                key={id}
                className="inline-flex items-center gap-1.5 rounded-plan border border-line px-2 py-0.5 font-mono text-xs"
              >
                <span
                  aria-hidden
                  className="h-2.5 w-2.5 rounded-plan border border-ink/30"
                  style={{ background: classColor(Number(id)) }}
                />
                <span className="text-ink-muted">{id}</span>
                {name}
              </li>
            ))}
          </ul>
        </section>
      )}

      {metrics.length > 0 && (
        <section className="border-t border-line px-5 py-4">
          <h3 className="plan-label mb-2 text-[10px]!">Metrics (as declared by the model)</h3>
          <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-1 font-mono text-xs">
            {metrics.map(([key, value]) => (
              <div key={key} className="contents">
                <dt className="text-ink-muted">{key}</dt>
                <dd className="break-words">{formatMetric(value)}</dd>
              </div>
            ))}
          </dl>
        </section>
      )}
    </article>
  )
}

export default function Models() {
  const queryClient = useQueryClient()
  const models = useQuery({ queryKey: ['models'], queryFn: api.models })
  // A rescan is the only way the API reports refused folders, so run one when
  // the page opens as well as on demand.
  const scan = useQuery<ModelScan>({
    queryKey: ['models-scan'],
    queryFn: api.rescanModels,
    staleTime: 0,
  })
  const rescan = useMutation({
    mutationFn: api.rescanModels,
    onSuccess: (result) => {
      queryClient.setQueryData(['models-scan'], result)
      void queryClient.invalidateQueries({ queryKey: ['models'] })
    },
  })
  const errors = scan.data?.errors ?? []
  const list = models.data ?? []

  return (
    <div className="mx-auto w-full max-w-6xl px-6 py-8">
      <div className="mb-6 flex items-end justify-between gap-4">
        <div>
          <h1 className="text-lg font-semibold">Models</h1>
          <p className="mt-1 text-sm text-ink-muted">
            {list.length} installed. Each is a folder in <code className="font-mono">models/</code>{' '}
            with a <code className="font-mono">model.yaml</code>; new folders are picked up
            automatically.
          </p>
        </div>
        <button
          onClick={() => rescan.mutate()}
          disabled={rescan.isPending}
          className="shrink-0 rounded-plan border border-line bg-paper-raised px-3 py-1.5 text-sm transition-colors hover:border-accent hover:text-accent disabled:opacity-50"
        >
          {rescan.isPending ? 'Rescanning…' : 'Rescan folder'}
        </button>
      </div>

      {errors.length > 0 && (
        <section
          aria-label="Refused model folders"
          className="mb-6 rounded-plan border border-warn/50 bg-warn/10 px-5 py-4"
        >
          <h2 className="plan-label mb-2 text-warn!">
            {errors.length} folder{errors.length === 1 ? '' : 's'} not loaded
          </h2>
          <ul className="space-y-1.5 text-sm">
            {errors.map((e) => (
              <li key={e.directory}>
                <span className="font-mono font-semibold">{e.directory}/</span>{' '}
                <span className="break-words text-ink-muted">{e.reason}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {models.isLoading ? (
        <p className="text-sm text-ink-muted">Loading models…</p>
      ) : models.isError ? (
        <p role="alert" className="text-sm text-danger">
          Could not load models: {models.error.message}
        </p>
      ) : list.length === 0 ? (
        <p className="rounded-plan border border-line bg-paper-raised px-5 py-6 text-sm text-ink-muted">
          No models installed. Add a folder with the weights and a{' '}
          <code className="font-mono">model.yaml</code> to <code className="font-mono">models/</code>{' '}
          — see <code className="font-mono">docs/user-guide.md</code>, section 2.
        </p>
      ) : (
        <div className="grid grid-cols-1 items-start gap-5 lg:grid-cols-2">
          {list.map((m) => (
            <ModelCard key={m.id} model={m} />
          ))}
        </div>
      )}
    </div>
  )
}
