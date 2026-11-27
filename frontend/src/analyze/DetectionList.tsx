import { useEffect, useRef } from 'react'
import { classColor } from '../lib/palette'
import type { Detection } from './types'

interface Props {
  detections: Detection[]
  selectedId: number | null
  onSelect: (id: number) => void
}

export default function DetectionList({ detections, selectedId, onSelect }: Props) {
  const refs = useRef(new Map<number, HTMLButtonElement>())

  useEffect(() => {
    if (selectedId !== null) {
      refs.current.get(selectedId)?.scrollIntoView({ block: 'nearest' })
    }
  }, [selectedId])

  if (detections.length === 0) {
    return (
      <p className="px-4 py-6 text-sm text-ink-muted">
        No detections above the threshold on this frame.
      </p>
    )
  }

  return (
    <ul className="divide-y divide-line">
      {detections.map((d) => (
        <li key={d.id}>
          <button
            ref={(el) => {
              if (el) refs.current.set(d.id, el)
              else refs.current.delete(d.id)
            }}
            onClick={() => onSelect(d.id)}
            className={`flex w-full items-center gap-3 px-4 py-2 text-left transition-colors ${
              d.id === selectedId ? 'bg-accent/10' : 'hover:bg-paper'
            }`}
          >
            <span
              aria-hidden
              className="h-3 w-3 shrink-0 rounded-plan border border-ink/30"
              style={{ background: classColor(d.class_id) }}
            />
            <span className="min-w-0 flex-1">
              <span className="block text-sm">{d.class_name}</span>
              {d.pixel_bbox && (
                <span className="block truncate font-mono text-[11px] text-ink-muted">
                  [{d.pixel_bbox.map((v) => v.toFixed(0)).join(', ')}]
                </span>
              )}
            </span>
            <span className="font-mono text-sm">{d.confidence.toFixed(2)}</span>
          </button>
        </li>
      ))}
    </ul>
  )
}
