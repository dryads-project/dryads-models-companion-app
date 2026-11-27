// Flattened, non-null detection used by the Analyze UI (features endpoint rows
// of kind 'detection' always carry these fields).
export interface Detection {
  id: number
  class_id: number
  class_name: string
  confidence: number
  pixel_bbox: [number, number, number, number] | null
  frame_index: number
  file: string
  time_s: number | null
}
