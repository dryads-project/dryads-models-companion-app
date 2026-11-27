# Design tokens

The subject's world is cartographic: survey plans, contour sheets, field
notebooks. The UI borrows that restraint — a paper ground, ink hairlines,
monospaced coordinates, one deliberate accent — and refuses the default
dashboard look (glassy cards, gradient buttons, rounded blobs).

The theme is **forest**: green-tinted paper and ink under a dark canopy-green
header. Orange is reserved for fire itself (the ignition point and the
simulation's time ramp), so it never competes with interface chrome.

All tokens live in `frontend/src/index.css` as a Tailwind v4 `@theme` block;
these tables are the source of intent, the CSS is the source of truth.

## Palette — interface

| Token | Hex | Use |
|---|---|---|
| `paper` | `#EDF2E8` | page ground (sage survey paper) |
| `paper-raised` | `#F8FAF4` | panels, cards, table rows |
| `ink` | `#17261C` | primary text, plan lines (deep forest) |
| `ink-muted` | `#56675A` | secondary text |
| `line` | `#C9D5C3` | hairline borders (always 1px) |
| `accent` | `#2F6B3F` | actions, focus, progress — forest green |
| `accent-deep` | `#1F4D2C` | accent hover/pressed |
| `canopy` | `#1C3626` | the header band — the one dark surface |
| `canopy-ink` | `#E6EFE0` | text on the header band |
| `leaf` | `#9FD18B` | active nav, online dot and focus ring on the header band |
| `fire` | `#C2410C` | ignition marker and raster-coverage outline only — fire stays fire-coloured, and reads against the green ground |
| `ok` | `#3F7D20` | healthy / completed status |
| `warn` | `#A16207` | validation hints, SUSPECT state, degraded states |
| `danger` | `#B91C1C` | failures |

No webfonts — the deployment is air-gapped. System stacks only:

- **UI text**: `system-ui, "Segoe UI", sans-serif`
- **Data** (coordinates, confidences, ids, timestamps, frame counters):
  `ui-monospace, "SF Mono", Menlo, Consolas, monospace` — anything a surveyor
  would write in a field book is monospaced.
- Section labels are set like plan annotations: uppercase, `text-xs`,
  letterspaced, muted ink, mono.

## Geometry

- Radius: **2px** everywhere (`--radius-plan`). Survey plans don't have pills.
- Borders: 1px `line`; separation by hairline, not by drop shadow.
- Spacing on a 4px base grid.

## Overlay palette — detections on imagery

Class colours are **fixed by class id** and identical in the backend annotator
(`dryads/runners/vision/annotate.py`) and the frontend canvas
(`frontend/src/lib/palette.ts`), so a server-rendered overlay and the live
canvas never disagree.

| class id (mod 6) | Hex | Stroke pattern |
|---|---|---|
| 0 | `#FF7850` | solid |
| 1 | `#3CC8FF` | dashed `8 4` |
| 2 | `#78DC5A` | dotted `2 3` |
| 3 | `#FF78C8` | dash-dot `10 3 2 3` |
| 4 | `#F0E63C` | dashed `5 5` |
| 5 | `#A08CFF` | dotted `1 4` |

Hard rules (from PROJECT_BRIEF.md §6.3):

- Never hue alone: every box carries a stroke *pattern* and a text label
  (`class conf`).
- Legible on any imagery: every colour stroke is cased by a wider
  semi-transparent dark stroke, and labels get a dark halo (`paint-order:
  stroke`). Verified against dark-forest and bright bare-earth imagery.

## Motion & accessibility floor

- Transitions: 120ms ease-out, used sparingly (hover, selection).
- `prefers-reduced-motion: reduce` collapses all animation/transitions.
- Focus: 2px solid `accent`, offset 2px, on `:focus-visible` — never removed.
- Layout is designed at 1280px laptop width and up. Mobile is not a target.
