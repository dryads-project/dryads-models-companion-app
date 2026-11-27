// Typed API client. Attaches the optional bearer token and signals 401s so the
// shell can prompt for a token.

export interface Health {
  status: string
  database: string
  auth: 'open' | 'token'
  basemap_url: string // server-configured default basemap; '' = none (air-gapped)
}

export interface ModelManifest {
  id: string
  name: string
  version: string
  description: string
  task: 'detect' | 'segment' | 'simulate'
  modality: string
  classes: Record<string, string> | null
  license: string | null
  metrics: Record<string, unknown>
  citation: string | null
  authors: string[]
  runtime: { format: string; file: string; providers: string[] }
  input: { width: number; height: number; layout: string; color: string } | null
  output: { decoder: string; nms: { iou: number; conf: number } } | null
  simulation: {
    kind: string
    grid: { area_m: number; fine_cell_m: number; coarse_cell_m: number }
  } | null
}

export interface ModelScan {
  models: string[]
  errors: { directory: string; reason: string }[]
}

export interface Source {
  id: string
  kind: string
  filename: string | null
}

export interface Job {
  id: string
  model_id: string
  source_id: string
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  progress: number
  params: Record<string, unknown>
  error: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  // Present in the job listing only.
  source_kind?: 'upload' | 'stream' | 'simulation' | null
  source_name?: string | null
  simulation_id?: string | null
}

export interface FeatureProperties {
  model_id: string
  kind: string
  class_id: number | null
  class_name: string | null
  confidence: number | null
  pixel_bbox: [number, number, number, number] | null
  frame_index: number | null
  t: string | null
  attrs: Record<string, unknown>
}

export interface GeoFeature {
  type: 'Feature'
  id: number
  geometry: unknown
  properties: FeatureProperties
}

export interface FeatureCollection {
  type: 'FeatureCollection'
  features: GeoFeature[]
}

export interface Asset {
  id: string
  kind: string
  s3_key: string
  content_type: string | null
  frame_index: number | null
  url: string
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message)
  }
}

const TOKEN_KEY = 'dryads_api_token'
export const getToken = (): string | null => localStorage.getItem(TOKEN_KEY)
export const setToken = (token: string): void => localStorage.setItem(TOKEN_KEY, token)

export const UNAUTHORIZED_EVENT = 'dryads:unauthorized'

function authHeaders(init?: HeadersInit): Headers {
  const headers = new Headers(init)
  const token = getToken()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  return headers
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, { ...init, headers: authHeaders(init.headers) })
  if (response.status === 401) {
    window.dispatchEvent(new Event(UNAUTHORIZED_EVENT))
    throw new ApiError(401, 'unauthorized')
  }
  if (!response.ok) {
    let detail = response.statusText
    try {
      const body = (await response.json()) as { detail?: string }
      if (body.detail) detail = body.detail
    } catch {
      // non-JSON error body; keep the status text
    }
    throw new ApiError(response.status, detail)
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export interface WeatherPoint {
  hour: number
  temp_c: number
  humidity_pct: number
  wind_speed_kmh: number
  wind_dir_deg: number
}

export interface SimulationCreate {
  model_id: string
  ignition: { type: 'Point' | 'Polygon'; coordinates: unknown }
  weather: WeatherPoint[]
  duration_hours: number
  timestep_minutes: number
}

export interface SimulationOut {
  id: string
  job_id: string
  model_id: string
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  progress: number
  error: string | null
  params: Record<string, unknown>
  created_at: string
}

export interface SimulationContext {
  bounds: [number, number, number, number] | null
  center: [number, number] | null
}

export const api = {
  health: () => request<Health>('/api/health'),
  models: () => request<ModelManifest[]>('/api/models'),
  /** Rescan the models folder; reports refused folders and why. */
  rescanModels: () => request<ModelScan>('/api/models/reload', { method: 'POST' }),
  jobs: () => request<Job[]>('/api/jobs?limit=200'),

  createSimulation: (payload: SimulationCreate) =>
    request<SimulationOut>('/api/simulations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  simulation: (id: string) => request<SimulationOut>(`/api/simulations/${id}`),
  isochrones: (id: string) => request<FeatureCollection>(`/api/simulations/${id}/isochrones`),
  simulationContext: () =>
    request<SimulationContext>('/api/simulations/context'),

  /** Terrain render of the raster coverage, as an object URL (null if unavailable). */
  simulationPreviewUrl: async (): Promise<string | null> => {
    const response = await fetch('/api/simulations/preview.png', { headers: authHeaders() })
    if (!response.ok) return null
    return URL.createObjectURL(await response.blob())
  },

  uploadSource: (file: File): Promise<Source> => {
    const form = new FormData()
    form.append('file', file)
    return request<Source>('/api/sources', { method: 'POST', body: form })
  },

  registerStream: (url: string, name?: string) =>
    request<Source>('/api/sources/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url, name: name || null }),
    }),

  deleteJob: (id: string) => request<void>(`/api/jobs/${id}`, { method: 'DELETE' }),

  jobEventsUrl: (id: string): string => {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    const token = getToken()
    return `${proto}://${location.host}/ws/jobs/${id}${token ? `?token=${encodeURIComponent(token)}` : ''}`
  },

  createJob: (modelId: string, sourceId: string, params: Record<string, unknown> = {}) =>
    request<Job>('/api/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_id: modelId, source_id: sourceId, params }),
    }),

  job: (id: string) => request<Job>(`/api/jobs/${id}`),
  features: (id: string) => request<FeatureCollection>(`/api/jobs/${id}/features`),
  assets: (id: string) => request<Asset[]>(`/api/jobs/${id}/assets`),

  download: async (
    id: string,
    format: 'coco' | 'yolo' | 'csv' | 'geojson',
    filters: { minConf?: number; classIds?: number[] | null } = {},
  ): Promise<void> => {
    const query = new URLSearchParams({ format })
    if (filters.minConf !== undefined) query.set('min_conf', filters.minConf.toFixed(2))
    for (const classId of filters.classIds ?? []) query.append('class_id', String(classId))
    const response = await fetch(`/api/jobs/${id}/export?${query.toString()}`, {
      headers: authHeaders(),
    })
    if (response.status === 401) window.dispatchEvent(new Event(UNAUTHORIZED_EVENT))
    if (!response.ok) throw new ApiError(response.status, `export ${format} failed`)
    const blob = await response.blob()
    const disposition = response.headers.get('content-disposition') ?? ''
    const name = /filename="([^"]+)"/.exec(disposition)?.[1] ?? `job-${id}.${format}`
    const anchor = document.createElement('a')
    anchor.href = URL.createObjectURL(blob)
    anchor.download = name
    anchor.click()
    // Revoke after the click has been handled; revoking synchronously cancels
    // the download in some browsers.
    window.setTimeout(() => URL.revokeObjectURL(anchor.href), 10_000)
  },
}
