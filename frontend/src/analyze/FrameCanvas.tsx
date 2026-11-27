import { useEffect, useState } from 'react'
import { classColor, classDash } from '../lib/palette'
import type { Detection } from './types'

interface Props {
  url: string
  detections: Detection[]
  selectedId: number | null
  onSelect: (id: number) => void
}

export default function FrameCanvas({ url, detections, selectedId, onSelect }: Props) {
  const [dims, setDims] = useState<{ w: number; h: number } | null>(null)

  // Reset when the frame changes so a stale viewBox never maps boxes wrongly.
  useEffect(() => setDims(null), [url])

  const labelSize = dims ? Math.max(12, dims.w / 55) : 12

  return (
    <div className="relative inline-block max-w-full">
      <img
        src={url}
        alt="Analyzed frame"
        draggable={false}
        className="block max-h-[70vh] max-w-full select-none"
        onLoad={(e) => setDims({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
      />
      {dims && (
        <svg
          viewBox={`0 0 ${dims.w} ${dims.h}`}
          className="absolute inset-0 h-full w-full"
          role="img"
          aria-label={`${detections.length} detections`}
        >
          {detections.map((d) => {
            if (!d.pixel_bbox) return null
            const [x1, y1, x2, y2] = d.pixel_bbox
            const color = classColor(d.class_id)
            const isSelected = d.id === selectedId
            return (
              <g key={d.id} onClick={() => onSelect(d.id)} className="cursor-pointer">
                {/* dark casing so the colour stroke reads on any imagery */}
                <rect
                  x={x1}
                  y={y1}
                  width={x2 - x1}
                  height={y2 - y1}
                  fill={isSelected ? `${color}22` : 'none'}
                  stroke="rgba(10,10,10,0.65)"
                  strokeWidth={isSelected ? 5 : 4}
                  vectorEffect="non-scaling-stroke"
                />
                <rect
                  x={x1}
                  y={y1}
                  width={x2 - x1}
                  height={y2 - y1}
                  fill="none"
                  stroke={color}
                  strokeWidth={isSelected ? 3 : 1.75}
                  strokeDasharray={classDash(d.class_id) || undefined}
                  vectorEffect="non-scaling-stroke"
                />
                <text
                  x={x1}
                  y={Math.max(y1 - labelSize * 0.4, labelSize)}
                  fill={color}
                  stroke="rgba(10,10,10,0.85)"
                  strokeWidth={labelSize / 5}
                  paintOrder="stroke"
                  fontFamily="ui-monospace, Menlo, monospace"
                  fontSize={labelSize}
                >
                  {d.class_name} {d.confidence.toFixed(2)}
                </text>
              </g>
            )
          })}
        </svg>
      )}
    </div>
  )
}
