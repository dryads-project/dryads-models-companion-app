import maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import { useEffect, useRef, useState } from 'react'
// Air-gapped default: plain ground + graticule; a tile URL is the user's own
// configured network source (§1 non-goals). Shared plumbing in lib/mapstyle.
import { buildStyle, graticuleLines, useBasemap } from '../lib/mapstyle'
import { CLASS_COLORS } from '../lib/palette'

export interface MapPoint {
  id: number
  class_id: number
  class_name: string
  confidence: number
  lon: number
  lat: number
}

interface Props {
  points: MapPoint[]
  selectedId: number | null
  onSelect: (id: number) => void
}

function graticule(points: MapPoint[]): GeoJSON.FeatureCollection {
  if (points.length === 0) return { type: 'FeatureCollection', features: [] }
  const lons = points.map((p) => p.lon)
  const lats = points.map((p) => p.lat)
  const span = Math.max(
    Math.max(...lons) - Math.min(...lons),
    Math.max(...lats) - Math.min(...lats),
    1e-4,
  )
  const pad = span * 4
  return graticuleLines(
    Math.min(...lons) - pad,
    Math.min(...lats) - pad,
    Math.max(...lons) + pad,
    Math.max(...lats) + pad,
  )
}

function toFeatureCollection(points: MapPoint[]): GeoJSON.FeatureCollection {
  return {
    type: 'FeatureCollection',
    features: points.map((p) => ({
      type: 'Feature',
      id: p.id,
      properties: { ...p },
      geometry: { type: 'Point', coordinates: [p.lon, p.lat] },
    })),
  }
}

const colorExpression = (): maplibregl.ExpressionSpecification => [
  'match',
  ['%', ['get', 'class_id'], 6],
  0, CLASS_COLORS[0],
  1, CLASS_COLORS[1],
  2, CLASS_COLORS[2],
  3, CLASS_COLORS[3],
  4, CLASS_COLORS[4],
  5, CLASS_COLORS[5],
  '#888888',
]

export default function MapView({ points, selectedId, onSelect }: Props) {
  const containerRef = useRef<HTMLDivElement>(null)
  const mapRef = useRef<maplibregl.Map | null>(null)
  const pointsRef = useRef(points)
  pointsRef.current = points
  const { url: tileUrl, set: setTileUrl } = useBasemap()
  const [tileDraft, setTileDraft] = useState(tileUrl)
  useEffect(() => setTileDraft(tileUrl), [tileUrl])

  useEffect(() => {
    if (!containerRef.current) return
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: buildStyle(tileUrl || null),
      attributionControl: false,
    })
    mapRef.current = map
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-left')
    map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }))
    map.addControl(new maplibregl.AttributionControl({ compact: true }))

    map.on('load', () => {
      const current = pointsRef.current
      map.addSource('graticule', { type: 'geojson', data: graticule(current) })
      map.addLayer({
        id: 'graticule',
        type: 'line',
        source: 'graticule',
        paint: { 'line-color': '#b9c9b2', 'line-width': 1 },
      })
      map.addSource('detections', { type: 'geojson', data: toFeatureCollection(current) })
      map.addLayer({
        id: 'detections-casing',
        type: 'circle',
        source: 'detections',
        paint: { 'circle-radius': 8, 'circle-color': 'rgba(10,10,10,0.6)' },
      })
      map.addLayer({
        id: 'detections',
        type: 'circle',
        source: 'detections',
        paint: {
          'circle-radius': 6,
          'circle-color': colorExpression(),
          'circle-stroke-width': 1.5,
          'circle-stroke-color': '#f8faf4',
        },
      })
      map.on('click', 'detections', (e) => {
        const feature = e.features?.[0]
        if (!feature) return
        const props = feature.properties as unknown as MapPoint
        onSelect(Number(props.id))
        const body = document.createElement('div')
        body.style.cssText = 'font-family:ui-monospace,monospace;font-size:12px'
        const name = document.createElement('strong')
        name.textContent = String(props.class_name)
        body.append(
          name,
          ` ${Number(props.confidence).toFixed(2)}`,
          document.createElement('br'),
          `${Number(props.lon).toFixed(6)}, ${Number(props.lat).toFixed(6)}`,
        )
        new maplibregl.Popup({ closeButton: false }).setLngLat(e.lngLat).setDOMContent(body).addTo(map)
      })
      map.on('mouseenter', 'detections', () => (map.getCanvas().style.cursor = 'pointer'))
      map.on('mouseleave', 'detections', () => (map.getCanvas().style.cursor = ''))

      if (current.length > 0) {
        const bounds = new maplibregl.LngLatBounds()
        for (const p of current) bounds.extend([p.lon, p.lat])
        map.fitBounds(bounds, { padding: 80, maxZoom: 17, duration: 0 })
      }
    })

    return () => {
      mapRef.current = null
      map.remove()
    }
    // Recreate the map when the basemap changes; data updates go via setData below.
  }, [tileUrl, onSelect])

  useEffect(() => {
    const map = mapRef.current
    const source = map?.getSource<maplibregl.GeoJSONSource>('detections')
    source?.setData(toFeatureCollection(points))
    map?.getSource<maplibregl.GeoJSONSource>('graticule')?.setData(graticule(points))
  }, [points])

  useEffect(() => {
    const map = mapRef.current
    if (map?.getLayer('detections')) {
      map.setPaintProperty('detections', 'circle-radius', [
        'case',
        ['==', ['id'], selectedId ?? -1],
        9,
        6,
      ])
    }
  }, [selectedId])

  return (
    <div className="relative h-full w-full">
      <div ref={containerRef} className="h-full w-full" />
      <form
        className="absolute right-2 top-2 flex items-center gap-1 rounded-plan border border-line bg-paper-raised/95 px-2 py-1"
        onSubmit={(e) => {
          e.preventDefault()
          setTileUrl(tileDraft.trim())
        }}
      >
        <input
          type="text"
          value={tileDraft}
          onChange={(e) => setTileDraft(e.target.value)}
          placeholder="XYZ tile URL (optional, needs network)"
          className="w-64 bg-transparent font-mono text-[11px] outline-none"
          aria-label="Basemap tile URL"
        />
        <button type="submit" className="font-mono text-[11px] text-accent hover:text-accent-deep">
          set
        </button>
      </form>
    </div>
  )
}
