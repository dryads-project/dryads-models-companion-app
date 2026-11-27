// Fixed per-class overlay palette — must stay in lockstep with the backend
// annotator (dryads/runners/vision/annotate.py) and docs/design-tokens.md.
// Never hue alone: each class also gets a stroke pattern, and boxes are always
// labelled.

export const CLASS_COLORS = [
  '#FF7850',
  '#3CC8FF',
  '#78DC5A',
  '#FF78C8',
  '#F0E63C',
  '#A08CFF',
] as const

export const CLASS_DASHES = ['', '8 4', '2 3', '10 3 2 3', '5 5', '1 4'] as const

export const classColor = (id: number): string => CLASS_COLORS[((id % 6) + 6) % 6]
export const classDash = (id: number): string => CLASS_DASHES[((id % 6) + 6) % 6]
