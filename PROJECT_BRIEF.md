# Dryads Stack — project brief

> **How to use this file.** Keep it in the repo root as `PROJECT_BRIEF.md`. It is the
> authoritative spec. Work through the milestones in section 9 **in order**, stop
> at the end of each one, run the tests, and report before starting the next.
> Where this document and your instincts disagree, this document wins — except
> for section 5, where the model files on disk win over everything.

---

## 0. As-built state — read before the spec

Sections 1–10 are the original spec and are kept unchanged. This section records
what the repository actually looks like today, where it differs.

The product name is **Dryads Companion App** (UI, README, API title, docs). The
spec below still says "Dryads Stack"; the Python package, CLI, Compose project
and `DRYADS_*` variables are unchanged.

### Progress

M0–M7 are implemented. M8 is partly done: the Models (`/models`) and Jobs
(`/jobs`) pages exist. Still outstanding: no `dryads benchmark` command or
`POST /api/benchmark`, no `docs/adding-a-model.md` or `docs/api.md`, no demo
clips in `data/demo/`, no stored per-job logs (the Jobs page shows status and
the error message only), `docs/user-guide.md` covers adding a model
but is not the full M8 walkthrough, README funding/citation placeholders
unfilled. The manifest accepts a `postprocess` block but nothing consumes it
(the false-positive filter is not implemented).

### Commands

Everything runs in Docker; the host needs nothing else.

```sh
make up              # build + start the full stack (frontend on :8080, API on :8000)
make test            # rebuild api image, run the whole backend suite
make check           # ruff + mypy --strict (backend), eslint + tsc (frontend)
make check-backend   # or check-frontend, individually

# One test file / one test (rebuild first — see below):
docker compose build api
docker compose run --rm api pytest -q tests/test_decoders.py
docker compose run --rm api pytest -q tests/test_jobs_flow.py -k test_zip_of_images

# Pure unit tests (decoders, nms, projectors, manifest…) need no services:
docker compose run --rm --no-deps api pytest -q tests/test_projectors.py

# CLI inside the image:
docker compose run --rm --no-deps api dryads infer --model <id> --input <path>
docker compose run --rm --no-deps api dryads make-demo-data   # regenerate data/demo rasters
```

- **The backend image `COPY`s the source; there is no bind mount.** Any backend
  edit needs `docker compose build api` before `docker compose run` sees it.
  `make test` and `make check-backend` do this for you.
- Frontend checks run as a Docker build stage (`docker build --target check
  ./frontend`), not a container command. For iterative frontend work, `npm run dev` in `frontend/`
  proxies `/api` and `/ws` to `localhost:8000`.
- The API container runs `alembic upgrade head` on start. Migrations live in
  `backend/alembic/versions/`, named `YYYYMMDD_NNNN_slug.py`.

### How the pieces fit

- **Job flow.** API routers create a `jobs` row and `.send()` a Dramatiq actor
  (`dryads/tasks/`: `run_detection_job`, `run_stream_job`, `run_simulation_job`).
  Each actor is a thin wrapper around an `async execute_*_job(job_id)` that
  builds its own engine. Tests call `execute_*_job` directly in-process — no
  worker is involved — so keep all logic in those functions, not in the actor.
- **Live events.** Workers publish JSON to a Redis pub/sub channel per job
  (`channel_for` in `tasks/stream.py`); `api/ws.py` only relays that channel to
  the socket. Stream jobs publish state, log and frame events; detection jobs
  publish preview frames only. Progress for detection and simulation jobs is
  `jobs.progress`, which the frontend polls. With a token set,
  WS auth is `?token=`, since browsers cannot set headers on WebSockets.
- **Stored files are served same-origin.** By default `presigned_get` returns a
  path under `/storage/`, signed for `minio:9000`; `frontend/nginx.conf` (and
  the Vite dev proxy) forward it with that exact `Host` header so the signature
  holds. Browsers therefore need only the app's own address. Setting
  `DRYADS_S3_PUBLIC_ENDPOINT` switches back to direct object-storage URLs.
- **Shared pieces for video and events.** `tasks/events.py` holds
  `JobEventPublisher`/`channel_for` (used by stream *and* detection jobs — the
  Analyze progress view shows detection jobs' preview frames);
  `runners/vision/video.py` holds `H264Writer`, used for Monitor clips and for
  the `annotated_video` asset a video analysis produces.
- **Stream loop stays live.** `tasks/stream.py` decodes on a reader thread
  (`LatestFrameReader`) that keeps only the newest frame; the loop drops the
  rest when inference is slower than the camera. So `frame_no` jumps, the
  scheduler is asked `infer_due(frames_since_infer)` rather than
  `should_infer(frame_no)`, and `ClipRecorder` timestamps frames by their
  position in the source stream so clips play at real speed.
- **Registry.** `get_registry()` is a process-wide singleton that rescans when
  a cheap stat signature of `models/` changes, on every access. Invalid model
  directories are recorded as scan errors and never half-loaded.
- **Cached singletons.** `get_settings()` is `lru_cache`d, and the engine and
  registry are module-level. Tests that change env vars must call
  `get_settings.cache_clear()`, `reset_engine()` and `reset_registry()`; the
  fixtures in `tests/conftest.py` (`registry_env`, `sim_env`, `db_env`) do it.
- **Tests and services.** Integration tests use the real Postgres/Redis/MinIO/
  MediaMTX from Compose. A separate `dryads_test` database is created and
  migrated by a session fixture. Models under test are generated on the fly: a
  constant-output ONNX detector (`toy-detect`) and a random-weight simulation
  checkpoint built from `tests/fixtures/*.json`. Real weights are never needed.
- **Runner cache.** Jobs obtain their `VisionRunner` from `get_runner()` in
  `runners/vision/infer.py`, which keeps the last two ONNX sessions alive per
  worker process, keyed on the model directory's file mtimes.
- **Job state in the frontend.** The active Analyze job and simulation ids are
  kept in `sessionStorage` (`lib/useStoredId.ts`), the Monitor job in
  `localStorage`. Long-running jobs render the shared `lib/ProgressPanel.tsx`,
  which by decision shows only a percentage and elapsed time — no pipeline
  stage names.
- **Confidence floor.** `CONF_FLOOR = 0.05` in `tasks/detection.py` is the
  store-everything threshold from §4.2. `VisionRunner` lowers the manifest's
  `nms.conf` to that floor for jobs; the manifest value survives only as the
  slider's starting point (`attrs.conf_default`). `dryads infer` passes no
  floor and uses the manifest value as is.

### Fire evolution, as delivered (supersedes the §5 hypothesis)

The delivered model is **not** a single autoregressive network. It is a hybrid:
a 20 m level-set physics simulator (pure NumPy/SciPy) coupled with a 100 m
transformer, run in a fuse-and-restart cycle. `best.pt` is a `state_dict` for
the transformer only. `docs/fire-evolution-analysis.md` is the reference; read
it before touching anything under `runners/simulation/`.

- `runners/simulation/vendor/` is the delivered code, **byte-identical on
  purpose**. Do not edit, reformat or type it; it is excluded from ruff and
  mypy. It uses flat imports (`from fire_model import …`), so importing
  `dryads.runners.simulation.vendor` first puts that directory on `sys.path`.
- `runners/simulation/hybrid.py` is our orchestration. It replaces the
  delivery's data acquisition (Copernicus STAC, Open-Meteo) with local rasters
  (`DRYADS_DEM_PATH`, `DRYADS_LANDCOVER_PATH`) and user-supplied weather, to
  keep the no-egress rule. Landcover is Sentinel-2 SCL codes, not CORINE.
- The manifest `simulation:` block is `kind: hybrid_increment_transformer` plus
  optional `grid`, `time`, `mask_threshold`; the model directory must also hold
  `run_metadata.json` and `preprocess_spec.json` next to the weights.
- `pandas` and `scipy` are dependencies because the vendored code needs them.

### Other deviations from the spec text

- Decoders live in `dryads/decoders/` (§2), not `runners/vision/decoders/`
  (§4.3). There is an extra `yolo_v4` (darknet) decoder. New decoders are
  registered in the `DECODERS` dict in `decoders/__init__.py`.
- The frontend does not use deck.gl; isochrones and detections are plain
  MapLibre layers. Styling is Tailwind v4 via the Vite plugin, with tokens from
  `docs/design-tokens.md`.
- **No georeference form in Analyze.** The pinhole/homography input UI from M4
  was removed at the owner's request. The projectors, the `params.projector`
  job parameter and the read-only map view (shown only when a job's features
  carry geometry) remain, so georeferenced jobs can still be submitted through
  the API.
- **Forest theme.** Green palette with a dark `canopy` header; orange (`fire`)
  is reserved for the ignition marker and coverage outline. See
  `docs/design-tokens.md`.
- `GET /api/jobs` rows carry `source_kind`, `source_name` and `simulation_id`
  (joined), which the Jobs page uses to label and reopen jobs. Storage keys
  shared between the Jobs page and the workspaces live in `lib/useStoredId.ts`.
- **`license` is optional in the manifest** (§3.1 has it as a fixed field) and
  the user-facing documents do not mention licences, at the owner's request.
  The frontend no longer displays the licence either (Models cards, Analyze
  picker); the API still returns it.
- **Documents.** `docs/build_pdf.py` builds the formal PDFs from Markdown
  (`user-guide`, `quick-start-guide`, `dryads-models-documentation`). The
  quick start guide's screenshots live in `docs/screenshots/`; they were taken
  by driving the running app with a headless browser and must be retaken when
  the UI changes.
- **No open-access banner.** §7 asks the frontend to show a banner when
  `DRYADS_API_TOKEN` is unset; it was removed at the owner's request. `/api/health`
  still reports `auth: open|token`.
- `GET /api/jobs/{id}/export` also takes `min_conf` and repeatable `class_id`,
  and the Analyze export buttons pass the on-screen filters.
- Extra endpoints beyond §4.2: `GET /api/sources`, `GET /api/simulations`,
  `GET /api/simulations/context` and `/preview.png` (raster coverage and a
  hillshade preview for the Simulate map).
- `DRYADS_BASEMAP_URL` optionally sets an XYZ basemap. Unset is the default
  and keeps the deployment air-gapped; when set, the synthetic terrain preview
  and graticule are hidden.
- `compose.gpu.yaml` adds a `worker-gpu` service with device access, but the
  image is still the CPU build (CPU-only torch wheel, `onnxruntime` not
  `-gpu`). GPU inference is not yet real.
- `fire-evolution-model/` (the delivery drop) and everything in `models/` are
  git-ignored. Neither is available in a clean clone.

---

## 1. What we are building

An open-source, self-hostable web application that lets anyone load and operate
the Dryads deliverable models:

| Model | Format | Task |
|---|---|---|
| Fire / smoke detection | ONNX | Object detection, 2 classes (`smoke=0`, `fire=1`) |
| Waste detection | ONNX | Object detection, class map from manifest |
| Fire evolution | PyTorch `.pt` | Spatio-temporal simulation over a geographic area |

The single organising idea: **every model output becomes a georeferenced,
time-stamped feature in one shared store.** Detections and simulated fire fronts
land in the same PostGIS table with geometry, timestamp, class and confidence.
One map, one timeline, three model families. Build toward that spine; do not
build three unrelated tools that share a navbar.

The second organising idea: **models are plugins, not code.** A model is a
directory with a manifest. Adding a model means adding a directory. Nobody should
have to fork the application to run their own weights.

### Non-goals — do not build these

- No CIVICS integration, no alerting/notification pipeline, no webhook fan-out.
- No multi-tenancy, no user accounts, no RBAC. Single deployment, optional
  shared bearer token.
- No digital twin functionality.
- No model training or fine-tuning. Inference and simulation only.
- No telemetry, analytics, crash reporting, or any outbound call to a service we
  control. This is a public research deliverable; it must run fully air-gapped.
- No cloud-provider-specific services. Everything runs in Docker Compose.

---

## 2. Repository layout

```
dryads-stack/
├── PROJECT_BRIEF.md           # this file
├── README.md
├── LICENSE                    # Apache-2.0
├── compose.yaml
├── compose.gpu.yaml           # overlay, GPU profile
├── .env.example
├── Makefile
├── backend/
│   ├── pyproject.toml
│   ├── dryads/
│   │   ├── api/               # FastAPI routers
│   │   ├── core/              # config, db session, logging
│   │   ├── models/            # SQLAlchemy ORM + Pydantic schemas
│   │   ├── registry/          # manifest loading + validation
│   │   ├── runners/
│   │   │   ├── vision/        # ONNX detection
│   │   │   └── simulation/    # fire evolution
│   │   ├── decoders/          # yolo_v8.py, yolo_v5.py, raw_boxes.py
│   │   ├── geo/               # projectors, raster IO, vectorisation
│   │   ├── storage/           # MinIO/S3 wrapper
│   │   ├── tasks/             # Dramatiq actors
│   │   └── cli.py             # typer CLI
│   └── tests/
├── frontend/
│   ├── package.json
│   └── src/
├── models/                    # mounted volume, one dir per model
│   └── .gitkeep
├── docs/
│   ├── model-manifest.md
│   ├── adding-a-model.md
│   └── api.md
└── data/
    └── demo/                  # small sample clips + rasters
```

`models/` is a **mounted volume**, not repo content. Weights are never committed.

---

## 3. Core contracts

These three contracts are load-bearing. Get them right before writing anything
else. Everything downstream depends on them staying stable.

### 3.1 Model manifest

Each model directory contains `model.yaml`. Validate it with Pydantic on load;
refuse to register an invalid manifest and log a precise reason.

```yaml
id: fire-smoke-yolov9s          # unique, slug, immutable
name: Fire and smoke detection
version: 1.0.0
description: Detects smoke plumes and open flame in RGB imagery.
task: detect                    # detect | segment | simulate
modality: image                 # image | geospatial

runtime:
  format: onnx                  # onnx | torchscript | torch_pickle
  file: model.onnx              # relative to model dir
  providers:                    # tried in order, first available wins
    - TensorrtExecutionProvider
    - CUDAExecutionProvider
    - CPUExecutionProvider

input:
  width: 640
  height: 640
  layout: NCHW                  # NCHW | NHWC
  color: RGB                    # RGB | BGR
  letterbox: true
  pad_value: 114
  scale: 0.003921568627451      # 1/255
  mean: [0.0, 0.0, 0.0]
  std:  [1.0, 1.0, 1.0]

output:
  decoder: yolo_v8              # named entry in dryads.decoders
  layout: "1,4+nc,8400"         # documentation; decoder asserts against it
  nms:
    iou: 0.45
    conf: 0.25
    class_agnostic: false
    max_det: 300

classes:
  0: smoke
  1: fire

postprocess:                    # optional, detection models only
  false_positive_filter:
    enabled: false
    motion: {min_area_ratio: 0.0005}
    flicker: {window: 12, min_variance: 4.0}

metrics:                        # free-form, rendered on the model card
  dataset: dryads-fire-smoke-v1
  samples: 19979
  map50: null
  map50_95: null

license: CC-BY-4.0
citation: null                  # DOI once minted
authors: [SCAN Lab, NKUA]
```

For `task: simulate` the `input`/`output` blocks are replaced by a
`simulation:` block whose shape you will derive in section 5. **Do not invent it
now.**

The registry watches `models/` and hot-reloads on change. `GET /api/models`
returns the parsed manifests.

### 3.2 The feature store

One table holds everything any model produces. This is the spine.

```sql
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE features (
  id           BIGSERIAL PRIMARY KEY,
  job_id       UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
  model_id     TEXT NOT NULL,
  kind         TEXT NOT NULL,              -- 'detection' | 'isochrone' | 'perimeter'
  class_id     INTEGER,
  class_name   TEXT,
  confidence   REAL,
  geom         geometry(Geometry, 4326),   -- NULL when not georeferenced
  pixel_bbox   JSONB,                      -- [x1,y1,x2,y2] in source pixels
  frame_index  INTEGER,
  t            TIMESTAMPTZ,                -- valid-from
  t_end        TIMESTAMPTZ,                -- valid-to, isochrones only
  attrs        JSONB NOT NULL DEFAULT '{}'
);

CREATE INDEX features_geom_idx ON features USING GIST (geom);
CREATE INDEX features_job_t_idx ON features (job_id, t);
CREATE INDEX features_job_class_idx ON features (job_id, class_id);
```

Supporting tables: `sources`, `jobs`, `assets`, `simulations`. Keep them thin —
the interesting data is in `features`.

A detection from a non-georeferenced source has `geom IS NULL` and a populated
`pixel_bbox`. This is the normal case, not an error. The Analyze workspace must
work fully without any geometry.

### 3.3 Projectors

`dryads/geo/projector.py` converts pixel coordinates to WGS84. Three
implementations behind one protocol:

```python
class Projector(Protocol):
    def project(self, px: float, py: float) -> tuple[float, float] | None: ...
```

- `PinholeProjector` — camera intrinsics (fx, fy, cx, cy) plus platform pose
  (lat, lon, alt AGL, yaw, pitch, roll). Ray-cast to a flat ground plane by
  default; accept an optional DEM for terrain intersection. Return `None` when
  the ray does not intersect the ground (above horizon).
- `HomographyProjector` — four pixel↔lat/lon correspondences, `cv2.findHomography`.
  For fixed cameras.
- `NullProjector` — returns `None` always. The default.

Detections are projected from the **bottom-centre** of the bounding box, not the
centroid — that is the point most likely to touch the ground plane. Record the
projector type and its parameters in `features.attrs`.

---

## 4. Backend

### 4.1 Stack

Python 3.11. FastAPI + Uvicorn. SQLAlchemy 2.0 (async) + Alembic. Dramatiq +
Redis for jobs. Pydantic v2 for all schemas. `onnxruntime` / `onnxruntime-gpu`
for detection. `torch` for simulation. `rasterio`, `shapely`, `pyproj`,
`geoalchemy2` for geospatial. `opencv-python-headless` and `av` (PyAV) for
video. `boto3` or `minio` for object storage. `typer` for the CLI.

Do not add dependencies outside this list without asking.

### 4.2 API surface

```
GET    /api/health
GET    /api/models                          list manifests
GET    /api/models/{id}                     model card
POST   /api/models/reload                   force registry rescan

POST   /api/sources                          multipart upload -> MinIO
POST   /api/sources/stream                   register an RTSP/RTMP URL
GET    /api/sources/{id}

POST   /api/jobs                             {model_id, source_id, params}
GET    /api/jobs                             filter by status, model
GET    /api/jobs/{id}
DELETE /api/jobs/{id}                        cancel + cascade
GET    /api/jobs/{id}/features               GeoJSON FeatureCollection
                                             ?bbox= &t_start= &t_end= &min_conf=
                                             &class_id= &frame=
GET    /api/jobs/{id}/export                 ?format=geojson|coco|yolo|csv
GET    /api/jobs/{id}/assets                 annotated video, overlays, rasters

POST   /api/simulations                      see section 5
GET    /api/simulations/{id}
GET    /api/simulations/{id}/isochrones      GeoJSON, one feature per timestep

POST   /api/benchmark                        {model_id, dataset_path} -> job

WS     /ws/jobs/{id}                         progress, live detections, logs
```

Two rules:

1. **Confidence filtering happens at query time, not inference time.** Store
   every detection above a low floor (`conf >= 0.05`) and let `min_conf` filter
   on read. The reviewer needs to drag a slider and see results change instantly
   without re-running the model.
2. All feature responses are valid GeoJSON `FeatureCollection`s. Features with
   `geom IS NULL` are emitted with `"geometry": null` and their pixel box in
   `properties`. This is legal GeoJSON and keeps one response shape.

### 4.3 Vision runner

`dryads/runners/vision/`:

- `session.py` — builds an `InferenceSession` from a manifest, resolving the
  first available execution provider. Log which one was selected, loudly.
- `preprocess.py` — letterbox, colour convert, normalise, transpose. Return the
  transform parameters so boxes can be mapped back to original coordinates.
- `decoders/yolo_v8.py` — handles `[1, 4+nc, 8400]`: transpose, split boxes from
  scores, xywh→xyxy, per-class threshold, NMS. This is the layout the Dryads
  models export to; make it the default and get it exactly right.
- `decoders/yolo_v5.py` — `[1, n, 5+nc]` with objectness.
- `decoders/raw_boxes.py` — output is already NMS'd `[n, 6]`.
- `decoders/custom.py` — loads a `decode()` callable from a Python file inside
  the model directory. The escape hatch for third parties.

Runners process images, video files (via PyAV, with frame striding) and live
streams. For streams, implement the three-state scheduler:

- `IDLE` — inference every N frames (default 15).
- `SUSPECT` — any detection above `conf_low`; drop to every frame.
- `CONFIRMED` — K detections in M frames; stay at every frame, start recording,
  emit over WebSocket. Decay back to IDLE after a quiet period.

Between full inference passes in `SUSPECT`/`CONFIRMED`, interpolate boxes with a
lightweight tracker. Keep the tracker behind an interface so it can be swapped.

### 4.4 Workers and storage

Two worker types, selected by Compose profile:

- `worker-cpu` — always present. ONNX Runtime CPU, torch CPU. Slow but works on
  a laptop with no GPU. **This path is mandatory and must never break** — it is
  how most reviewers will first run the project.
- `worker-gpu` — CUDA/TensorRT providers, torch CUDA. Optional profile.

MinIO holds uploads, annotated outputs, exported rasters, and simulation frames.
Bucket layout: `sources/{source_id}/…`, `jobs/{job_id}/…`. Presigned URLs for
downloads; never proxy large files through the API.

---

## 5. Fire evolution — discovery before code

**A folder will be provided containing the `.pt` weights plus example Python
files showing how the model is used.** Treat that folder as the specification.

### Do this first, before writing any simulation code

1. Read every file in the provided folder. Run nothing blindly.
2. Determine, and write down with file/line evidence:
   - What is in the `.pt` — a `torch.jit` ScriptModule, a pickled `nn.Module`, or
     a `state_dict` that needs an architecture class from the examples.
   - The exact input tensor: shape, dtype, channel order and **what each channel
     means** (fuel/land cover? DEM or slope? wind u/v? humidity? current fire
     mask?).
   - Normalisation applied to each channel, and where those constants live.
   - The exact output tensor and its semantics — probability of burn, binary
     mask, arrival time, rate of spread?
   - Whether the model is single-step (applied autoregressively in a loop) or
     produces a full sequence in one pass.
   - The spatial grid: cell size in metres, expected CRS, expected extent.
   - The time step each forward pass represents.
   - Any static inputs that must be supplied from external data (DEM, land
     cover) versus user inputs (ignition point, weather).
3. Write `docs/fire-evolution-analysis.md` with those findings, including the
   minimal code path you traced from the examples.
4. **Stop and report.** Do not proceed to implementation until that document is
   reviewed.

### Working hypothesis to test, not to assume

A plausible shape is: a multi-channel raster stack of static terrain/fuel layers
plus dynamic weather plus the current fire mask, mapped to a next-step fire
mask, applied autoregressively for N steps. If the examples confirm this,
`simulation:` in the manifest looks roughly like:

```yaml
simulation:
  grid: {cell_size_m: 30, crs: EPSG:3857, patch: [128, 128]}
  timestep_minutes: 60
  max_steps: 48
  channels:
    - {name: elevation, source: static_raster, normalize: {mean: 0, std: 1}}
    - {name: slope, source: derived}
    - {name: fuel, source: static_raster, encoding: categorical}
    - {name: wind_u, source: user_input}
    - {name: wind_v, source: user_input}
    - {name: humidity, source: user_input}
    - {name: fire_mask, source: state}
  output: {name: burn_probability, threshold: 0.5}
```

If the examples contradict any of this, follow the examples. Note the
contradiction in the analysis document.

### Simulation runner requirements once the shape is known

- Accept `{ignition: GeoJSON Point or Polygon, weather: {...}, duration_hours,
  timestep_minutes}` at `POST /api/simulations`.
- Assemble the input stack: clip static rasters to the AOI around the ignition,
  reproject to the model CRS, resample to the model cell size.
- Ship a small demo DEM and land cover raster in `data/demo/` so a simulation can
  run out of the box without the user sourcing GIS data. Document where to get
  real layers (Copernicus DEM, CORINE land cover) in `docs/`.
- Run the autoregressive loop, writing each step's mask to MinIO as a COG.
- Vectorise each step to polygons with `rasterio.features.shapes` + shapely,
  simplify with a small tolerance, reproject to EPSG:4326, and insert into
  `features` with `kind='isochrone'`, `t` = step start, `t_end` = step end.
- The COGs are the scientific artifact; the polygons are what the map animates.

---

## 6. Frontend

### 6.1 Stack

React 18 + TypeScript + Vite. MapLibre GL JS for the base map (no Mapbox token,
ever). deck.gl for animated feature layers. TanStack Query for server state.
Tailwind. `react-map-gl` optional — plain MapLibre is fine and lighter.

### 6.2 Three workspaces, one shell

**Analyze** — the workspace most people will use first, so make it excellent.
Drop in images, a video, or a zip. Pick a model. Run. Then: a frame scrubber, a
confidence slider that filters client-side against already-fetched features, a
class filter, a detection list synced to the canvas, and export buttons. Must
work end to end with no map and no geometry.

**Monitor** — attach an RTSP URL, see the annotated stream with live boxes over
WebSocket, watch the scheduler state indicator change IDLE → SUSPECT →
CONFIRMED, review recorded confirmation clips.

**Simulate** — click an ignition point on the map, set wind speed/direction,
humidity and duration, run, then scrub a timeline that animates the isochrones.
Download the COG stack.

Plus **Models** — one card per registered model showing its manifest, class map,
metrics, license and citation. And **Jobs** — a plain table with status and logs.

### 6.3 Design direction

Do not ship the default dashboard look. This is a wildfire and environmental
monitoring tool for civil protection and municipal staff — the subject's own
world is cartographic: contour lines, hatched fills, monospaced coordinates,
survey-plan restraint. Choose a palette and type pairing deliberately from that
world and write it into `docs/design-tokens.md` before building components.

Two hard constraints regardless of direction:

- Detection class colours must be fixed and legible on both light and dark
  imagery, and must not rely on hue alone (add a stroke pattern or label).
- The map must remain readable over satellite basemaps. Test the overlay palette
  against both a dark forest tile and a bright bare-earth tile.

Quality floor, unannounced: keyboard focus visible, `prefers-reduced-motion`
respected, works down to a 1280px laptop. Mobile is not a target.

---

## 7. Deployment

`compose.yaml` — the default, CPU-only, must come up with `docker compose up`
and no editing:

`api`, `worker-cpu`, `postgres` (postgis/postgis:16-3.4), `redis`, `minio`,
`mediamtx`, `frontend` (nginx serving the built SPA + reverse proxying `/api`
and `/ws`).

`compose.gpu.yaml` — overlay adding `worker-gpu` with the NVIDIA runtime and
swapping the ONNX Runtime image.

Optional profile `titiler` for serving simulation COGs as tiles. If the
isochrone polygons prove sufficient for the map, leave TiTiler out of the
default path.

Config via environment variables only, all documented in `.env.example`. Optional
`DRYADS_API_TOKEN`; when unset, the API is open (dev default) and the frontend
shows a clear banner saying so.

---

## 8. Deliverable requirements

This is a funded public deliverable. These are not optional polish.

- Apache-2.0 for the code. Model weights carry their own license, declared per
  manifest; the app must display it on the model card.
- `docs/adding-a-model.md` — a complete walkthrough of registering a third-party
  ONNX model, with a worked example. This document is the actual deliverable as
  much as the code is.
- A `dryads benchmark` CLI command that re-runs a model against a labelled
  dataset and reproduces the metrics claimed in the manifest. Reproducibility is
  worth more to reviewers than another feature.
- `data/demo/` with a few short clips and a small raster, so the app does
  something interesting within a minute of install.
- OpenAPI spec committed to `docs/api.md` (generate it, don't hand-write).
- Funding acknowledgement in the README. Leave `CITATION.cff` and Zenodo DOI
  fields as clearly marked placeholders.
- No network egress at runtime beyond the user's own configured sources.

---

## 9. Milestones

Complete in order. At the end of each: run the test suite, run
`docker compose up` and verify it comes up clean, then stop and report before
continuing.

**M0 — Scaffold.** Repo layout, Compose stack, Alembic baseline migration,
`/api/health` green, frontend shell serving a blank three-route app. Acceptance:
`docker compose up` from a clean clone reaches a healthy health-check.

**M1 — Registry and vision inference.** Manifest schema + validation, registry
loader, ONNX session builder, preprocessing, `yolo_v8` decoder, NMS. A CLI
command `dryads infer --model <id> --input <path>` prints detections. Acceptance:
unit tests cover the decoder against a synthetic tensor with known boxes; CLI
runs a real ONNX model end to end on CPU.

**M2 — Jobs, storage, features.** Dramatiq workers, MinIO, full DB schema,
`POST /api/jobs`, feature writes, GeoJSON read endpoint with filters, exports.
Acceptance: upload an image via API, get back a job, poll it to `completed`,
fetch features as GeoJSON, export COCO.

**M3 — Analyze workspace.** Upload, model picker, results canvas, confidence
slider, class filter, detection list, exports. Acceptance: a person can go from
a folder of images to an exported COCO file without touching a terminal.

**M4 — Georeferencing.** The three projectors, telemetry/homography input UI,
map rendering of georeferenced detections. Acceptance: a detection with a known
projector configuration lands within tolerance of a hand-computed lat/lon in a
unit test.

**M5 — Monitor workspace.** MediaMTX integration, video decode loop, the
three-state scheduler, tracker interpolation, WebSocket overlays, confirmation
recording. Acceptance: a looping test RTSP source drives a visible state
transition and produces a recorded clip.

**M6 — Fire evolution analysis.** Section 5, steps 1–4 only. **Deliverable is
the analysis document, not code.** Stop here for review.

**M7 — Simulation runner and Simulate workspace.** Manifest extension, input
stack assembly, autoregressive loop, COG output, vectorisation to isochrones,
map ignition picker, weather form, timeline animation. Acceptance: clicking a
point on the demo raster produces an animating multi-step fire perimeter.

**M8 — Deliverable packaging.** Model cards, benchmark command, demo data,
`adding-a-model.md`, OpenAPI export, license and citation scaffolding, README.

---

## 10. Rules of engagement

- **Ask before deviating** on anything in sections 3 and 5. Those are contracts.
- **Do not guess the fire evolution interface.** If the provided examples are
  ambiguous, say exactly what is ambiguous and stop.
- Test the CPU path in every milestone. A GPU-only feature is a broken feature.
- Small commits, one concern each, conventional commit messages.
- `ruff` + `mypy --strict` on `backend/`, `eslint` + `tsc --noEmit` on
  `frontend/`. Wire them into a `make check` target and keep it green.
- Write tests as you go, not in a batch at the end. Decoders, projectors and
  vectorisation especially — those are the places where a silent numerical bug
  produces plausible-looking wrong answers.
- No placeholder or mock implementations left behind. If something cannot be
  finished, raise `NotImplementedError` with a message saying why, and list it in
  your milestone report.
- When a design choice is genuinely open, pick the option that makes it easier
  for a stranger to add their own model, and note the reasoning in a comment.