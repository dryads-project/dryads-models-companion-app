import { useQuery } from '@tanstack/react-query'
import maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import { useEffect, useMemo, useRef, useState } from 'react'
import { api, ApiError, type FeatureCollection, type WeatherPoint } from '../lib/api'
import { addContextLayers, buildStyle, useBasemap, withinBounds } from '../lib/mapstyle'
import ProgressPanel from '../lib/ProgressPanel'
import { SIMULATION_KEY, useStoredId } from '../lib/useStoredId'

type Bounds = [number, number, number, number]

function BasemapInput({ value, onApply }: { value: string; onApply: (url: string) => void }) {
  const [draft, setDraft] = useState(value)
  // The server default arrives after first render; keep the field in step.
  useEffect(() => setDraft(value), [value])
  return (
    <form
      className="absolute bottom-6 right-2 flex items-center gap-1 rounded-plan border border-line bg-paper-raised/95 px-2 py-1"
      onSubmit={(e) => {
        e.preventDefault()
        onApply(draft.trim())
      }}
    >
      <input
        type="text"
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        placeholder="XYZ tile URL (optional, needs network)"
        className="w-64 bg-transparent font-mono text-[11px] outline-none"
        aria-label="Basemap tile URL"
      />
      <button type="submit" className="font-mono text-[11px] text-accent hover:text-accent-deep">
        set
      </button>
    </form>
  )
}

export default function Simulate() {
  const [simId, setSimId] = useStoredId(SIMULATION_KEY)
  return simId ? (
    <SimulationResult simId={simId} onReset={() => setSimId(null)} />
  ) : (
    <SimulationSetup onStarted={setSimId} />
  )
}

// ---------------------------------------------------------------- setup

function SimulationSetup({ onStarted }: { onStarted: (id: string) => void }) {
  const models = useQuery({ queryKey: ['models'], queryFn: api.models })
  const context = useQuery({ queryKey: ['sim-context'], queryFn: api.simulationContext })
  const simModels = (models.data ?? []).filter((m) => m.task === 'simulate')
  const [modelId, setModelId] = useState('')
  const [ignition, setIgnition] = useState<[number, number] | null>(null)
  const [outsideClick, setOutsideClick] = useState(false)
  const [weather, setWeather] = useState({ temp: '30', humidity: '35', speed: '20', dir: '270' })
  const [duration, setDuration] = useState('3')
  const [timestep, setTimestep] = useState('30')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const { url: tileUrl, set: setTileUrl } = useBasemap()

  useEffect(() => {
    if (!modelId && simModels.length > 0) setModelId(simModels[0].id)
  }, [modelId, simModels])

  const containerRef = useRef<HTMLDivElement>(null)
  const markerRef = useRef<maplibregl.Marker | null>(null)
  const boundsRef = useRef<Bounds | null>(null)
  boundsRef.current = context.data?.bounds ?? null
  const ignitionRef = useRef<[number, number] | null>(null)
  ignitionRef.current = ignition

  useEffect(() => {
    if (!containerRef.current || context.isLoading) return
    const bounds = context.data?.bounds ?? null
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: buildStyle(tileUrl || null),
      center: context.data?.center ?? [23.7, 38.0],
      zoom: 11,
      attributionControl: false,
    })
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-left')
    map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }))
    map.addControl(new maplibregl.AttributionControl({ compact: true }))
    map.on('load', () => {
      addContextLayers(map, bounds)
      if (bounds) {
        map.fitBounds(
          [
            [bounds[0], bounds[1]],
            [bounds[2], bounds[3]],
          ],
          { padding: 60, duration: 0 },
        )
      }
    })
    if (ignitionRef.current) {
      markerRef.current = new maplibregl.Marker({ color: '#c2410c' })
        .setLngLat(ignitionRef.current)
        .addTo(map)
    }
    map.getCanvas().style.cursor = 'crosshair'
    map.on('click', (e) => {
      const { lng, lat } = e.lngLat
      if (!withinBounds(lng, lat, boundsRef.current)) {
        setOutsideClick(true)
        return
      }
      setOutsideClick(false)
      setIgnition([lng, lat])
      if (markerRef.current) markerRef.current.remove()
      markerRef.current = new maplibregl.Marker({ color: '#c2410c' })
        .setLngLat(e.lngLat)
        .addTo(map)
    })
    return () => {
      markerRef.current = null
      map.remove()
    }
    // Recreated when the basemap or raster context changes.
  }, [tileUrl, context.data, context.isLoading])

  const numbers = {
    temp: Number(weather.temp),
    humidity: Number(weather.humidity),
    speed: Number(weather.speed),
    dir: Number(weather.dir),
    duration: Number(duration),
    timestep: Number(timestep),
  }
  const blank = [...Object.values(weather), duration, timestep].some((v) => v.trim() === '')
  const problem = blank
    ? 'Fill in every field.'
    : !Object.values(numbers).every((v) => Number.isFinite(v))
      ? 'Every field must be a number.'
      : numbers.humidity < 0 || numbers.humidity > 100
        ? 'Humidity must be between 0 and 100 %.'
        : numbers.speed < 0
          ? 'Wind speed cannot be negative.'
          : numbers.duration <= 0 || numbers.duration > 24
            ? 'Duration must be between 0 and 24 hours.'
            : !Number.isInteger(numbers.timestep) || numbers.timestep <= 0
              ? 'Step must be a whole number of minutes.'
              : null
  const valid = ignition !== null && modelId !== '' && problem === null

  const run = async () => {
    if (!ignition) return
    setBusy(true)
    setError(null)
    const point: WeatherPoint = {
      hour: 0,
      temp_c: numbers.temp,
      humidity_pct: numbers.humidity,
      wind_speed_kmh: numbers.speed,
      wind_dir_deg: ((numbers.dir % 360) + 360) % 360,
    }
    try {
      const simulation = await api.createSimulation({
        model_id: modelId,
        ignition: { type: 'Point', coordinates: ignition },
        weather: [point],
        duration_hours: numbers.duration,
        timestep_minutes: numbers.timestep,
      })
      onStarted(simulation.id)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setBusy(false)
    }
  }

  const field =
    'w-full rounded-plan border border-line bg-paper-raised px-2 py-1 font-mono text-sm'

  const hint = outsideClick
    ? 'That point is outside the raster coverage — click inside the outlined area.'
    : ignition
      ? `Ignition: ${ignition[0].toFixed(5)}, ${ignition[1].toFixed(5)}`
      : context.data?.bounds
        ? 'Click inside the outlined area (raster coverage) to set the ignition point.'
        : 'No simulation rasters configured — see docs/simulation-data.md.'

  return (
    <div className="flex min-h-0 flex-1">
      <div className="relative min-w-0 flex-1">
        <div ref={containerRef} className="h-full w-full" />
        <p
          className={`absolute left-12 top-2.5 max-w-md rounded-plan border border-line bg-paper-raised/95 px-3 py-1.5 text-xs ${
            outsideClick ? 'text-danger' : 'text-ink-muted'
          }`}
        >
          {hint}
        </p>
        <BasemapInput value={tileUrl} onApply={setTileUrl} />
      </div>

      <aside className="w-80 shrink-0 overflow-auto border-l border-line bg-paper-raised p-4">
        <h2 className="plan-label mb-2">Model</h2>
        {simModels.length === 0 ? (
          <p className="text-sm text-ink-muted">
            No simulation models registered. Drop the fire evolution model into{' '}
            <code>models/</code>.
          </p>
        ) : (
          <select value={modelId} onChange={(e) => setModelId(e.target.value)} className={field}>
            {simModels.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
              </option>
            ))}
          </select>
        )}

        <h2 className="plan-label mb-2 mt-6">Weather</h2>
        <div className="grid grid-cols-2 gap-2">
          {(
            [
              ['temp', 'temp °C'],
              ['humidity', 'humidity %'],
              ['speed', 'wind km/h'],
              ['dir', 'wind from °'],
            ] as const
          ).map(([key, label]) => (
            <label key={key} className="block">
              <span className="plan-label block text-[10px]!">{label}</span>
              <input
                type="text"
                inputMode="decimal"
                value={weather[key]}
                onChange={(e) => setWeather((w) => ({ ...w, [key]: e.target.value }))}
                className={field}
              />
            </label>
          ))}
        </div>

        <h2 className="plan-label mb-2 mt-6">Run</h2>
        <div className="grid grid-cols-2 gap-2">
          <label className="block">
            <span className="plan-label block text-[10px]!">duration h</span>
            <input
              type="text"
              inputMode="decimal"
              value={duration}
              onChange={(e) => setDuration(e.target.value)}
              className={field}
            />
          </label>
          <label className="block">
            <span className="plan-label block text-[10px]!">step min</span>
            <input
              type="text"
              inputMode="decimal"
              value={timestep}
              onChange={(e) => setTimestep(e.target.value)}
              className={field}
            />
          </label>
        </div>

        <button
          disabled={!valid || busy}
          onClick={() => void run()}
          className="mt-6 w-full rounded-plan bg-accent px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-accent-deep disabled:cursor-not-allowed disabled:bg-line disabled:text-ink-muted"
        >
          {busy ? 'Starting…' : 'Run simulation'}
        </button>
        {problem && <p className="mt-3 text-xs text-warn">{problem}</p>}
        {!problem && !ignition && simModels.length > 0 && (
          <p className="mt-3 text-xs text-ink-muted">Pick an ignition point on the map to run.</p>
        )}
        {error && (
          <p role="alert" className="mt-3 text-sm text-danger">
            {error}
          </p>
        )}
      </aside>
    </div>
  )
}

// ---------------------------------------------------------------- result

interface Step {
  minutes: number
  areaKm2: number
}

function formatMinutes(minutes: number): string {
  if (minutes < 60) return `${minutes} min`
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  return m === 0 ? `${h} h` : `${h} h ${String(m).padStart(2, '0')}`
}

function SimulationResult({ simId, onReset }: { simId: string; onReset: () => void }) {
  const simulation = useQuery({
    queryKey: ['simulation', simId],
    queryFn: () => api.simulation(simId),
    retry: (count, error) => !(error instanceof ApiError && error.status === 404) && count < 2,
    refetchInterval: (query) => {
      if (query.state.error) return false
      const status = query.state.data?.status
      return status === 'completed' || status === 'failed' || status === 'cancelled' ? false : 1500
    },
  })
  const status = simulation.data?.status

  if (simulation.isError || status === 'failed' || status === 'cancelled') {
    const gone = simulation.error instanceof ApiError && simulation.error.status === 404
    const message = simulation.isError
      ? gone
        ? 'This simulation no longer exists on the server.'
        : `Could not load the simulation: ${simulation.error.message}`
      : status === 'cancelled'
        ? 'The simulation was cancelled.'
        : (simulation.data?.error ?? 'unknown error')
    return (
      <div className="mx-auto max-w-2xl px-6 py-10">
        <h2 className="plan-label mb-2 text-danger!">
          {simulation.isError
            ? 'Simulation unavailable'
            : status === 'cancelled'
              ? 'Cancelled'
              : 'Simulation failed'}
        </h2>
        <p className="rounded-plan border border-line bg-paper-raised px-4 py-3 font-mono text-sm break-words">
          {message}
        </p>
        <button
          onClick={onReset}
          className="mt-4 rounded-plan bg-accent px-4 py-1.5 text-sm text-white hover:bg-accent-deep"
        >
          New simulation
        </button>
      </div>
    )
  }
  if (status !== 'completed') {
    const jobId = simulation.data?.job_id
    // The physics stage of each cycle reports nothing until it is done (about
    // 40 % of a cycle; the delivered model's cycle is 3 simulated hours), so
    // let the bar estimate its way through that stretch.
    const hours = Number(simulation.data?.params.duration_hours ?? 3)
    const cycles = Math.max(1, Math.ceil((Number.isFinite(hours) ? hours : 3) / 3))
    return (
      <ProgressPanel
        title="Simulating fire evolution"
        progress={simulation.data?.progress ?? 0}
        waiting={status !== 'running'}
        startedAt={simulation.data?.created_at}
        estimateAhead={0.4 / cycles}
        onCancel={
          jobId
            ? () => {
                void api.deleteJob(jobId).catch(() => undefined)
                onReset()
              }
            : undefined
        }
      />
    )
  }
  return (
    <IsochroneViewer simId={simId} jobId={simulation.data?.job_id ?? ''} onReset={onReset} />
  )
}

function IsochroneViewer({
  simId,
  jobId,
  onReset,
}: {
  simId: string
  jobId: string
  onReset: () => void
}) {
  const isochrones = useQuery({
    queryKey: ['isochrones', simId],
    queryFn: () => api.isochrones(simId),
    staleTime: Infinity, // a completed simulation never changes
  })
  const assets = useQuery({
    queryKey: ['assets', jobId],
    queryFn: () => api.assets(jobId),
    enabled: jobId !== '',
  })
  const context = useQuery({ queryKey: ['sim-context'], queryFn: api.simulationContext })
  const { url: tileUrl, set: setTileUrl } = useBasemap()

  const steps = useMemo<Step[]>(
    () =>
      (isochrones.data?.features ?? [])
        .map((f) => ({
          minutes: Number(f.properties.attrs.minutes_from_ignition ?? 0),
          areaKm2: Number(f.properties.attrs.burned_area_km2 ?? 0),
        }))
        .sort((a, b) => a.minutes - b.minutes),
    [isochrones.data],
  )
  const [stepIdx, setStepIdx] = useState(0)
  const [playing, setPlaying] = useState(false)
  const current = steps[Math.min(stepIdx, steps.length - 1)]

  useEffect(() => {
    if (steps.length > 0) setStepIdx(steps.length - 1)
  }, [steps.length])

  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(
      () => setStepIdx((i) => (i + 1 >= steps.length ? (setPlaying(false), i) : i + 1)),
      700,
    )
    return () => window.clearInterval(timer)
  }, [playing, steps.length])

  const containerRef = useRef<HTMLDivElement>(null)
  const mapRef = useRef<maplibregl.Map | null>(null)
  const dataRef = useRef<FeatureCollection | null>(null)
  dataRef.current = isochrones.data ?? null
  const boundsRef = useRef<Bounds | null>(null)
  boundsRef.current = context.data?.bounds ?? null

  useEffect(() => {
    if (!containerRef.current || !isochrones.data) return
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: buildStyle(tileUrl || null),
      center: context.data?.center ?? [23.7, 38.0],
      zoom: 12,
      attributionControl: false,
    })
    mapRef.current = map
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-left')
    map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }))
    map.addControl(new maplibregl.AttributionControl({ compact: true }))
    map.on('load', () => {
      addContextLayers(map, boundsRef.current)
      // Draw order: features are painted in array order, so put the latest
      // (largest, blue) perimeter first and the earliest (smallest, red) last.
      // The early burn then sits on top instead of being buried under every
      // later perimeter.
      const minutesOf = (f: { properties: { attrs: Record<string, unknown> } }) =>
        Number(f.properties.attrs.minutes_from_ignition ?? 0)
      const collection = {
        type: 'FeatureCollection',
        features: [...(dataRef.current?.features ?? [])].sort(
          (x, y) => minutesOf(y) - minutesOf(x),
        ),
      }
      map.addSource('isochrones', { type: 'geojson', data: collection as GeoJSON.GeoJSON })
      const minutes = (dataRef.current?.features ?? []).map((f) =>
        Number(f.properties.attrs.minutes_from_ignition ?? 0),
      )
      const minMin = minutes.length > 0 ? Math.min(...minutes) : 0
      const maxMin = Math.max(minMin + 1, ...minutes)
      const range = maxMin - minMin
      // Temporal ramp: red where the fire is first, through orange and yellow,
      // to blue for the latest perimeter.
      const timeRamp: maplibregl.ExpressionSpecification = [
        'interpolate',
        ['linear'],
        ['coalesce', ['get', 'minutes_from_ignition', ['get', 'attrs']], 0],
        minMin, '#dc2626',
        minMin + range * 0.4, '#f97316',
        minMin + range * 0.7, '#eab308',
        maxMin, '#3b82f6',
      ]
      map.addLayer({
        id: 'iso-fill',
        type: 'fill',
        source: 'isochrones',
        paint: { 'fill-color': timeRamp, 'fill-opacity': 0.35 },
      })
      map.addLayer({
        id: 'iso-line',
        type: 'line',
        source: 'isochrones',
        paint: { 'line-color': timeRamp, 'line-width': 1.5 },
      })
      const bounds = new maplibregl.LngLatBounds()
      for (const f of dataRef.current?.features ?? []) {
        const geometry = f.geometry as { type?: string; coordinates?: unknown } | null
        if (!geometry?.coordinates) continue
        const walk = (coords: unknown): void => {
          if (Array.isArray(coords) && typeof coords[0] === 'number') {
            bounds.extend(coords as [number, number])
          } else if (Array.isArray(coords)) {
            coords.forEach(walk)
          }
        }
        walk(geometry.coordinates)
      }
      if (!bounds.isEmpty()) map.fitBounds(bounds, { padding: 80, duration: 0 })
    })
    return () => {
      mapRef.current = null
      map.remove()
    }
  }, [isochrones.data, tileUrl, context.data])

  // Show steps up to the scrubber position.
  useEffect(() => {
    const map = mapRef.current
    if (!map || !current || !map.getLayer('iso-fill')) return
    const filter: maplibregl.FilterSpecification = [
      '<=',
      ['coalesce', ['get', 'minutes_from_ignition', ['get', 'attrs']], 0],
      current.minutes,
    ]
    map.setFilter('iso-fill', filter)
    map.setFilter('iso-line', filter)
  }, [current])

  const rasters = (assets.data ?? []).filter((a) => a.kind === 'raster')

  return (
    <div className="flex min-h-0 flex-1">
      <div className="relative min-w-0 flex-1">
        <div ref={containerRef} className="h-full w-full" />
        <BasemapInput value={tileUrl} onApply={setTileUrl} />
      </div>
      <aside className="flex w-80 shrink-0 flex-col gap-4 overflow-auto border-l border-line bg-paper-raised p-4">
        <div>
          <h2 className="plan-label mb-2">Timeline</h2>
          {isochrones.isLoading ? (
            <p className="text-sm text-ink-muted">Loading perimeters…</p>
          ) : isochrones.isError ? (
            <p className="text-sm text-danger">Could not load perimeters: {isochrones.error.message}</p>
          ) : steps.length === 0 ? (
            <p className="text-sm text-ink-muted">No isochrones were produced.</p>
          ) : (
            <>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => {
                    if (!playing && stepIdx >= steps.length - 1) setStepIdx(0)
                    setPlaying((p) => !p)
                  }}
                  aria-label={playing ? 'Pause' : 'Play'}
                  className="rounded-plan border border-line px-2.5 py-1 font-mono text-sm hover:border-accent hover:text-accent"
                >
                  {playing ? '❚❚' : '▶'}
                </button>
                <input
                  type="range"
                  min={0}
                  max={Math.max(steps.length - 1, 0)}
                  step={1}
                  value={stepIdx}
                  onChange={(e) => {
                    setPlaying(false)
                    setStepIdx(Number(e.target.value))
                  }}
                  className="flex-1 accent-accent"
                  aria-label="Simulation timeline"
                />
              </div>
              {current && (
                <p className="mt-2 font-mono text-sm">
                  T+{formatMinutes(current.minutes)} ·{' '}
                  <span className="text-ink-muted">{current.areaKm2.toFixed(2)} km² burned</span>
                </p>
              )}
            </>
          )}
        </div>

        {rasters.length > 0 && (
          <div>
            <h2 className="plan-label mb-2">Burned-area rasters (COG)</h2>
            <ul className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-xs">
              {rasters.map((r) => (
                <li key={r.id}>
                  <a href={r.url} className="text-accent hover:text-accent-deep" download>
                    T+{formatMinutes(r.frame_index ?? 0)} ↓
                  </a>
                </li>
              ))}
            </ul>
          </div>
        )}

        <button
          onClick={onReset}
          className="mt-auto rounded-plan bg-accent px-4 py-2 text-sm text-white transition-colors hover:bg-accent-deep"
        >
          New simulation
        </button>
      </aside>
    </div>
  )
}
