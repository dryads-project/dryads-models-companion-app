import { useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import { classColor } from '../lib/palette'

function formatSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`
}

const VIDEO_EXTENSIONS = /\.(mp4|mov|avi|mkv|webm|m4v)$/i

export default function SetupPanel({ onStarted }: { onStarted: (jobId: string) => void }) {
  const models = useQuery({ queryKey: ['models'], queryFn: api.models })
  const detectModels = (models.data ?? []).filter((m) => m.task === 'detect')

  const [file, setFile] = useState<File | null>(null)
  const [modelId, setModelId] = useState('')
  const [stride, setStride] = useState(15)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (!modelId && detectModels.length > 0) setModelId(detectModels[0].id)
  }, [modelId, detectModels])

  const selectedModel = detectModels.find((m) => m.id === modelId)
  const isVideo = file ? file.type.startsWith('video/') || VIDEO_EXTENSIONS.test(file.name) : false

  const run = async () => {
    if (!file || !modelId) return
    setBusy(true)
    setError(null)
    try {
      const source = await api.uploadSource(file)
      const job = await api.createJob(modelId, source.id, {
        ...(isVideo ? { frame_stride: stride } : {}),
      })
      onStarted(job.id)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setBusy(false)
    }
  }

  return (
    <div className="mx-auto w-full max-w-2xl px-6 py-10">
      <section aria-label="Source">
        <h2 className="plan-label mb-2">01 · Source</h2>
        <div
          role="button"
          tabIndex={0}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click()
          }}
          onDragOver={(e) => {
            e.preventDefault()
            setDragOver(true)
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragOver(false)
            const dropped = e.dataTransfer.files[0]
            if (dropped) setFile(dropped)
          }}
          className={`cursor-pointer rounded-plan border border-dashed px-6 py-10 text-center transition-colors ${
            dragOver ? 'border-accent bg-accent/5' : 'border-line bg-paper-raised'
          }`}
        >
          {file ? (
            <p className="font-mono text-sm">
              {file.name} <span className="text-ink-muted">· {formatSize(file.size)}</span>
            </p>
          ) : (
            <p className="text-sm text-ink-muted">
              Drop an image, a video, or a zip of images — or click to browse.
            </p>
          )}
          <input
            ref={inputRef}
            type="file"
            accept="image/*,video/*,.zip"
            className="hidden"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
        </div>
        {isVideo && (
          <label className="mt-3 flex items-center gap-2 text-sm text-ink-muted">
            Analyze every
            <input
              type="number"
              min={1}
              value={stride}
              onChange={(e) => setStride(Math.max(1, Number(e.target.value)))}
              className="w-16 rounded-plan border border-line bg-paper-raised px-2 py-0.5 font-mono text-sm"
            />
            th frame
          </label>
        )}
      </section>

      <section aria-label="Model" className="mt-8">
        <h2 className="plan-label mb-2">02 · Model</h2>
        {models.isLoading ? (
          <p className="text-sm text-ink-muted">Loading models…</p>
        ) : detectModels.length === 0 ? (
          <p className="rounded-plan border border-line bg-paper-raised px-4 py-3 text-sm text-ink-muted">
            No detection models registered. Drop a model directory into <code>models/</code> — see{' '}
            <code>docs/model-manifest.md</code>.
          </p>
        ) : (
          <>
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
            {selectedModel && (
              <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-ink-muted">
                <span className="font-mono">{selectedModel.id}</span>
                <span>·</span>
                {Object.entries(selectedModel.classes ?? {}).map(([id, name]) => (
                  <span key={id} className="inline-flex items-center gap-1 font-mono">
                    <span
                      aria-hidden
                      className="inline-block h-2.5 w-2.5 rounded-plan"
                      style={{ background: classColor(Number(id)) }}
                    />
                    {name}
                  </span>
                ))}
              </div>
            )}
          </>
        )}
      </section>

      <section aria-label="Run" className="mt-8">
        <h2 className="plan-label mb-2">03 · Run</h2>
        <button
          disabled={!file || !modelId || busy}
          onClick={() => void run()}
          className="rounded-plan bg-accent px-6 py-2 text-sm font-medium text-white transition-colors hover:bg-accent-deep disabled:cursor-not-allowed disabled:bg-line disabled:text-ink-muted"
        >
          {busy ? 'Uploading…' : 'Run analysis'}
        </button>
        {error && <p className="mt-3 text-sm text-danger">{error}</p>}
      </section>
    </div>
  )
}
