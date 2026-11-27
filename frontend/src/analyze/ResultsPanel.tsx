import { useQuery } from '@tanstack/react-query'
import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import { api, ApiError } from '../lib/api'
import ProgressPanel from '../lib/ProgressPanel'
import { useJobFrames } from '../lib/useJobFrames'
import { classColor } from '../lib/palette'
import DetectionList from './DetectionList'
import FrameCanvas from './FrameCanvas'
import type { MapPoint } from './MapView'
import type { Detection } from './types'

// MapLibre is most of the bundle and only georeferenced jobs ever show a map.
const MapView = lazy(() => import('./MapView'))

const EXPORT_FORMATS = ['coco', 'yolo', 'csv', 'geojson'] as const

interface Props {
  jobId: string
  onReset: () => void
}

export default function ResultsPanel({ jobId, onReset }: Props) {
  const job = useQuery({
    queryKey: ['job', jobId],
    queryFn: () => api.job(jobId),
    retry: (count, error) => !(error instanceof ApiError && error.status === 404) && count < 2,
    refetchInterval: (query) => {
      if (query.state.error) return false
      const status = query.state.data?.status
      return status === 'completed' || status === 'failed' || status === 'cancelled' ? false : 800
    },
  })

  const status = job.data?.status
  const inProgress = !job.isError && status !== 'completed' && status !== 'failed' && status !== 'cancelled'
  // Annotated frames as the worker produces them, like the Monitor view.
  const liveFrame = useJobFrames(jobId, inProgress)
  if (job.isError || status === 'failed' || status === 'cancelled') {
    const gone = job.error instanceof ApiError && job.error.status === 404
    const message = job.isError
      ? gone
        ? 'This analysis no longer exists on the server.'
        : `Could not load the analysis: ${job.error.message}`
      : status === 'cancelled'
        ? 'The analysis was cancelled.'
        : (job.data?.error ?? 'unknown error')
    return (
      <div className="mx-auto max-w-2xl px-6 py-10">
        <h2 className="plan-label mb-2 text-danger!">
          {job.isError ? 'Analysis unavailable' : status === 'cancelled' ? 'Cancelled' : 'Job failed'}
        </h2>
        <p className="rounded-plan border border-line bg-paper-raised px-4 py-3 font-mono text-sm break-words">
          {message}
        </p>
        <button
          onClick={onReset}
          className="mt-4 rounded-plan bg-accent px-4 py-1.5 text-sm text-white hover:bg-accent-deep"
        >
          New analysis
        </button>
      </div>
    )
  }
  if (status !== 'completed') {
    return (
      <ProgressPanel
        title="Running inference"
        progress={job.data?.progress ?? 0}
        waiting={status !== 'running'}
        onCancel={() => {
          void api.deleteJob(jobId).catch(() => undefined)
          onReset()
        }}
      >
        {liveFrame && (
          <figure className="mt-5">
            <img
              src={`data:image/jpeg;base64,${liveFrame}`}
              alt="Live view of the frame being analysed, with detections"
              className="mx-auto max-h-[55vh] max-w-full border border-line"
            />
            <figcaption className="plan-label mt-2 text-center text-[10px]!">Live view</figcaption>
          </figure>
        )}
      </ProgressPanel>
    )
  }
  return <Results jobId={jobId} onReset={onReset} />
}

function Results({ jobId, onReset }: Props) {
  const featuresQuery = useQuery({ queryKey: ['features', jobId], queryFn: () => api.features(jobId) })
  const assetsQuery = useQuery({ queryKey: ['assets', jobId], queryFn: () => api.assets(jobId) })

  const detections = useMemo<Detection[]>(
    () =>
      (featuresQuery.data?.features ?? [])
        .filter((f) => f.properties.kind === 'detection')
        .map((f) => ({
          id: f.id,
          class_id: f.properties.class_id ?? 0,
          class_name: f.properties.class_name ?? String(f.properties.class_id),
          confidence: f.properties.confidence ?? 0,
          pixel_bbox: f.properties.pixel_bbox,
          frame_index: f.properties.frame_index ?? 0,
          file: String(f.properties.attrs.file ?? ''),
          time_s: typeof f.properties.attrs.time_s === 'number' ? f.properties.attrs.time_s : null,
        })),
    [featuresQuery.data],
  )

  const frames = useMemo(
    () =>
      (assetsQuery.data ?? [])
        .filter((a) => a.kind === 'frame')
        .sort((a, b) => (a.frame_index ?? 0) - (b.frame_index ?? 0)),
    [assetsQuery.data],
  )

  const classes = useMemo(() => {
    const map = new Map<number, string>()
    for (const d of detections) map.set(d.class_id, d.class_name)
    return [...map.entries()].sort((a, b) => a[0] - b[0])
  }, [detections])

  const defaultConf = useMemo(() => {
    const fromAttrs = featuresQuery.data?.features[0]?.properties.attrs.conf_default
    return typeof fromAttrs === 'number' ? fromAttrs : 0.25
  }, [featuresQuery.data])

  // id -> [lon, lat] for georeferenced detections (geometry is a GeoJSON Point).
  const coordsById = useMemo(() => {
    const map = new Map<number, [number, number]>()
    for (const f of featuresQuery.data?.features ?? []) {
      const geometry = f.geometry as { type?: string; coordinates?: [number, number] } | null
      if (geometry?.type === 'Point' && geometry.coordinates) {
        map.set(f.id, geometry.coordinates)
      }
    }
    return map
  }, [featuresQuery.data])

  const [minConf, setMinConf] = useState<number | null>(null)
  const conf = minConf ?? defaultConf
  const [hidden, setHidden] = useState<Set<number>>(new Set())
  const [frameIdx, setFrameIdx] = useState(0)
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [view, setView] = useState<'canvas' | 'video' | 'map'>('canvas')
  // Present for video sources: the whole clip with boxes drawn in.
  const annotatedVideo = useMemo(
    () => (assetsQuery.data ?? []).find((a) => a.kind === 'annotated_video') ?? null,
    [assetsQuery.data],
  )
  const views = [
    'canvas' as const,
    ...(annotatedVideo ? ['video' as const] : []),
    ...(coordsById.size > 0 ? ['map' as const] : []),
  ]

  const passing = useMemo(
    () => detections.filter((d) => d.confidence >= conf && !hidden.has(d.class_id)),
    [detections, conf, hidden],
  )
  const visible = useMemo(
    () => passing.filter((d) => d.frame_index === frameIdx),
    [passing, frameIdx],
  )
  // The map is spatial, not per-frame: every passing georeferenced detection.
  const mapPoints = useMemo<MapPoint[]>(
    () =>
      passing
        .filter((d) => coordsById.has(d.id))
        .map((d) => {
          const [lon, lat] = coordsById.get(d.id)!
          return {
            id: d.id,
            class_id: d.class_id,
            class_name: d.class_name,
            confidence: d.confidence,
            lon,
            lat,
          }
        }),
    [passing, coordsById],
  )
  // Detections carry the dense processed-frame index; look frames up by it
  // rather than by array position, so a missing frame asset cannot shift boxes
  // onto the wrong image.
  const currentFrame = frames.find((f) => f.frame_index === frameIdx) ?? frames[frameIdx]
  const frameLabel = useMemo(
    () => detections.find((d) => d.frame_index === frameIdx)?.file,
    [detections, frameIdx],
  )

  // Frame scrubbing from the keyboard, unless focus is in a form control.
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return
      if (e.key === 'ArrowLeft') setFrameIdx((i) => Math.max(0, i - 1))
      if (e.key === 'ArrowRight') setFrameIdx((i) => Math.min(frames.length - 1, i + 1))
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [frames.length])

  const [exporting, setExporting] = useState<string | null>(null)
  const [exportError, setExportError] = useState<string | null>(null)
  // Exports carry what is on screen: the confidence threshold and class filter.
  const exportAs = async (format: (typeof EXPORT_FORMATS)[number]) => {
    setExporting(format)
    setExportError(null)
    try {
      await api.download(jobId, format, {
        minConf: conf,
        classIds: hidden.size > 0 ? classes.map(([id]) => id).filter((id) => !hidden.has(id)) : null,
      })
    } catch (err) {
      setExportError(err instanceof Error ? err.message : String(err))
    } finally {
      setExporting(null)
    }
  }

  const selectFromList = (id: number) => {
    setSelectedId(id)
    const det = detections.find((d) => d.id === id)
    if (det && det.frame_index !== frameIdx) setFrameIdx(det.frame_index)
  }

  if (featuresQuery.isLoading || assetsQuery.isLoading) {
    return <p className="px-6 py-10 text-sm text-ink-muted">Loading results…</p>
  }
  if (featuresQuery.isError || assetsQuery.isError) {
    return (
      <div className="mx-auto max-w-2xl px-6 py-10">
        <h2 className="plan-label mb-2 text-danger!">Could not load results</h2>
        <p className="rounded-plan border border-line bg-paper-raised px-4 py-3 font-mono text-sm">
          {(featuresQuery.error ?? assetsQuery.error)?.message}
        </p>
        <button
          onClick={onReset}
          className="mt-4 rounded-plan bg-accent px-4 py-1.5 text-sm text-white hover:bg-accent-deep"
        >
          New analysis
        </button>
      </div>
    )
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex flex-wrap items-center gap-x-8 gap-y-2 border-b border-line bg-paper-raised px-5 py-2.5">
        <label className="flex items-center gap-2">
          <span className="plan-label">Confidence</span>
          <input
            type="range"
            min={0.05}
            max={1}
            step={0.01}
            value={conf}
            onChange={(e) => setMinConf(Number(e.target.value))}
            className="w-40 accent-accent"
          />
          <span className="w-10 font-mono text-sm">{conf.toFixed(2)}</span>
        </label>

        <div className="flex items-center gap-2">
          <span className="plan-label">Classes</span>
          {classes.map(([id, name]) => (
            <button
              key={id}
              aria-pressed={!hidden.has(id)}
              onClick={() =>
                setHidden((prev) => {
                  const next = new Set(prev)
                  if (next.has(id)) next.delete(id)
                  else next.add(id)
                  return next
                })
              }
              className={`flex items-center gap-1.5 rounded-plan border px-2 py-0.5 font-mono text-xs transition-colors ${
                hidden.has(id)
                  ? 'border-line text-ink-muted line-through'
                  : 'border-ink/40 text-ink'
              }`}
            >
              <span
                aria-hidden
                className="h-2.5 w-2.5 rounded-plan"
                style={{ background: classColor(id), opacity: hidden.has(id) ? 0.3 : 1 }}
              />
              {name}
            </button>
          ))}
        </div>

        <span className="font-mono text-xs text-ink-muted">
          {passing.length}/{detections.length} detections
        </span>

        {views.length > 1 && (
          <div className="flex rounded-plan border border-line" role="tablist" aria-label="View">
            {views.map((v) => (
              <button
                key={v}
                role="tab"
                aria-selected={view === v}
                onClick={() => setView(v)}
                className={`px-3 py-1 font-mono text-xs uppercase transition-colors ${
                  view === v ? 'bg-accent text-white' : 'text-ink-muted hover:text-ink'
                }`}
              >
                {v === 'canvas' ? 'frames' : v}
              </button>
            ))}
          </div>
        )}

        <div className="ml-auto flex items-center gap-2">
          {annotatedVideo && (
            <a
              href={annotatedVideo.url}
              download={`analysis-${jobId.slice(0, 8)}.mp4`}
              title="Download the whole video with detection boxes drawn in"
              className="rounded-plan border border-accent bg-accent/10 px-2.5 py-1 font-mono text-xs uppercase text-accent-deep transition-colors hover:bg-accent hover:text-white"
            >
              Video ↓
            </a>
          )}
          {EXPORT_FORMATS.map((format) => (
            <button
              key={format}
              onClick={() => void exportAs(format)}
              disabled={exporting !== null}
              title={`Export the ${passing.length} detections passing the current filters`}
              className="rounded-plan border border-line bg-paper px-2.5 py-1 font-mono text-xs uppercase transition-colors hover:border-accent hover:text-accent disabled:opacity-50"
            >
              {format}
            </button>
          ))}
          <button
            onClick={onReset}
            className="rounded-plan bg-accent px-3 py-1 text-sm text-white transition-colors hover:bg-accent-deep"
          >
            New analysis
          </button>
        </div>
      </div>
      {exportError && (
        <p role="alert" className="border-b border-line px-5 py-1.5 text-sm text-danger">
          {exportError}
        </p>
      )}

      <div className="flex min-h-0 flex-1">
        {view === 'video' && annotatedVideo ? (
          <div className="flex min-w-0 flex-1 flex-col items-center overflow-auto p-5">
            <video
              key={annotatedVideo.url}
              src={annotatedVideo.url}
              controls
              autoPlay
              muted
              playsInline
              className="max-h-[72vh] max-w-full border border-line bg-black"
            />
            <p className="mt-3 max-w-2xl text-center text-xs text-ink-muted">
              The whole video with detection boxes drawn in, at the model&rsquo;s default confidence
              ({defaultConf.toFixed(2)}). The confidence and class filters above apply to the Frames
              view and the exports, not to this recording.
            </p>
          </div>
        ) : view === 'map' ? (
          <div className="min-h-[60vh] min-w-0 flex-1">
            <Suspense fallback={<p className="px-6 py-10 text-sm text-ink-muted">Loading map…</p>}>
              <MapView points={mapPoints} selectedId={selectedId} onSelect={setSelectedId} />
            </Suspense>
          </div>
        ) : (
        <div className="flex min-w-0 flex-1 flex-col items-center overflow-auto p-5">
          {currentFrame ? (
            <FrameCanvas
              url={currentFrame.url}
              detections={visible}
              selectedId={selectedId}
              onSelect={setSelectedId}
            />
          ) : (
            <p className="text-sm text-ink-muted">No frames were stored for this job.</p>
          )}

          {frames.length > 1 && (
            <div className="mt-4 flex w-full max-w-3xl items-center gap-3 font-mono text-xs">
              <button
                onClick={() => setFrameIdx((i) => Math.max(0, i - 1))}
                disabled={frameIdx === 0}
                aria-label="Previous frame"
                className="rounded-plan border border-line px-2 py-1 disabled:opacity-40"
              >
                ◀
              </button>
              <input
                type="range"
                min={0}
                max={frames.length - 1}
                step={1}
                value={frameIdx}
                onChange={(e) => setFrameIdx(Number(e.target.value))}
                className="flex-1 accent-accent"
                aria-label="Frame scrubber"
              />
              <button
                onClick={() => setFrameIdx((i) => Math.min(frames.length - 1, i + 1))}
                disabled={frameIdx === frames.length - 1}
                aria-label="Next frame"
                className="rounded-plan border border-line px-2 py-1 disabled:opacity-40"
              >
                ▶
              </button>
              <span className="whitespace-nowrap">
                FRAME {frameIdx + 1}/{frames.length}
              </span>
            </div>
          )}
          {frameLabel && (
            <p className="mt-2 max-w-full truncate font-mono text-xs text-ink-muted">{frameLabel}</p>
          )}
        </div>
        )}

        <aside className="w-80 shrink-0 overflow-auto border-l border-line bg-paper-raised">
          <h2 className="plan-label border-b border-line px-4 py-2">
            Detections · frame {frameIdx + 1}
          </h2>
          <DetectionList detections={visible} selectedId={selectedId} onSelect={selectFromList} />
        </aside>
      </div>
    </div>
  )
}
