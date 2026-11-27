// Shared map plumbing for the air-gapped default: plain ground + graticule +
// a server-rendered terrain preview of the raster coverage, with an optional
// user-configured XYZ tile basemap (their own network source).

import { useQuery } from '@tanstack/react-query'
import type maplibregl from 'maplibre-gl'
import { useCallback, useState } from 'react'
import { api } from './api'

export const BASEMAP_KEY = 'dryads_basemap_url'

export const storedBasemap = (): string => localStorage.getItem(BASEMAP_KEY) ?? ''

/** Effective basemap: per-browser override first, then the server default. */
export function useBasemap(): { url: string; set: (url: string) => void } {
  const health = useQuery({ queryKey: ['health'], queryFn: api.health, staleTime: 60_000 })
  const [override, setOverride] = useState(storedBasemap)
  const set = useCallback((url: string) => {
    localStorage.setItem(BASEMAP_KEY, url)
    setOverride(url)
  }, [])
  return { url: override || health.data?.basemap_url || '', set }
}

export function buildStyle(tileUrl: string | null): maplibregl.StyleSpecification {
  const style: maplibregl.StyleSpecification = {
    version: 8,
    sources: {},
    layers: [{ id: 'bg', type: 'background', paint: { 'background-color': '#e2eadb' } }],
  }
  if (tileUrl) {
    style.sources.basemap = {
      type: 'raster',
      tiles: [tileUrl],
      tileSize: 256,
      attribution: tileUrl.includes('openstreetmap.org')
        ? '© OpenStreetMap contributors'
        : '',
    }
    style.layers.push({ id: 'basemap', type: 'raster', source: 'basemap' })
  }
  return style
}

export function graticuleLines(
  west: number,
  south: number,
  east: number,
  north: number,
): GeoJSON.FeatureCollection {
  const span = Math.max(east - west, north - south, 1e-4)
  const step = [10, 5, 1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001].find((s) => span / s >= 3) ?? 0.001
  const w = Math.floor(west / step) * step
  const e = Math.ceil(east / step) * step
  const s = Math.floor(south / step) * step
  const n = Math.ceil(north / step) * step
  const features: GeoJSON.Feature[] = []
  for (let lon = w; lon <= e + 1e-12; lon += step) {
    features.push({
      type: 'Feature',
      properties: {},
      geometry: { type: 'LineString', coordinates: [[lon, s], [lon, n]] },
    })
  }
  for (let lat = s; lat <= n + 1e-12; lat += step) {
    features.push({
      type: 'Feature',
      properties: {},
      geometry: { type: 'LineString', coordinates: [[w, lat], [e, lat]] },
    })
  }
  return { type: 'FeatureCollection', features }
}

export function boundsPolygon(bounds: [number, number, number, number]): GeoJSON.Feature {
  const [west, south, east, north] = bounds
  return {
    type: 'Feature',
    properties: {},
    geometry: {
      type: 'Polygon',
      coordinates: [
        [[west, south], [east, south], [east, north], [west, north], [west, south]],
      ],
    },
  }
}

/** Coverage outline, plus — only when no real basemap is loaded — a graticule
 * and the server-rendered terrain preview so the blank air-gapped canvas has
 * something to show. Call inside the map 'load' handler. */
export function addContextLayers(
  map: maplibregl.Map,
  bounds: [number, number, number, number] | null,
): void {
  if (!bounds) return
  const [west, south, east, north] = bounds
  const hasBasemap = map.getLayer('basemap') !== undefined

  if (!hasBasemap) {
    const padW = (east - west) * 0.6
    const padH = (north - south) * 0.6
    map.addSource('graticule', {
      type: 'geojson',
      data: graticuleLines(west - padW, south - padH, east + padW, north + padH),
    })
    map.addLayer({
      id: 'graticule',
      type: 'line',
      source: 'graticule',
      paint: { 'line-color': '#a3b59c', 'line-width': 1 },
    })
  }

  map.addSource('coverage', { type: 'geojson', data: boundsPolygon(bounds) })
  map.addLayer({
    id: 'coverage-line',
    type: 'line',
    source: 'coverage',
    paint: { 'line-color': '#c2410c', 'line-width': 2, 'line-dasharray': [4, 3] },
  })

  if (hasBasemap) return

  // Hillshaded DEM + landcover render draped over the coverage area, slotted
  // beneath the graticule. Arrives async; the map may be gone by then.
  void api
    .simulationPreviewUrl()
    .then((url) => {
      if (!url) return
      try {
        map.addSource('terrain-preview', {
          type: 'image',
          url,
          coordinates: [
            [west, north],
            [east, north],
            [east, south],
            [west, south],
          ],
        })
        map.addLayer(
          {
            id: 'terrain-preview',
            type: 'raster',
            source: 'terrain-preview',
            paint: { 'raster-opacity': 0.95, 'raster-fade-duration': 0 },
          },
          'graticule',
        )
      } catch {
        URL.revokeObjectURL(url) // map was destroyed before the preview arrived
      }
    })
    .catch(() => undefined)
}

export const withinBounds = (
  lon: number,
  lat: number,
  bounds: [number, number, number, number] | null,
): boolean =>
  bounds === null ||
  (lon >= bounds[0] && lon <= bounds[2] && lat >= bounds[1] && lat <= bounds[3])
