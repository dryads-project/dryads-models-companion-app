# Dryads Companion App

An open-source, self-hostable companion web application for using and testing
the Dryads deliverable models: fire/smoke detection and waste detection (ONNX object
detection) and fire evolution simulation (PyTorch). Every model output becomes a
georeferenced, time-stamped feature in a shared PostGIS store — one map, one
timeline, three model families.

Models are plugins: a model is a directory with a `model.yaml` manifest dropped
into the `models/` volume. Nobody has to fork this application to run their own
weights. See the [user guide](docs/user-guide.md) for how to run the app, use
each workspace, and add a model, and [docs/model-manifest.md](docs/model-manifest.md)
for the manifest reference.

## What is in the app

| Page | Purpose |
|---|---|
| Analyze | run a detection model on images, a video or a zip; filter, inspect, export (COCO, YOLO, CSV, GeoJSON) |
| Monitor | watch an RTSP/RTMP stream live with detection boxes; confirmed episodes are recorded as clips |
| Simulate | pick an ignition point and weather, get an animated fire perimeter and GeoTIFFs |
| Models | a card per installed model: classes, declared metrics, license, citation |
| Jobs | every run on the server, to reopen or delete |

## Documentation

- [User guide](docs/user-guide.md) — install, add models, use each page, configure, troubleshoot
- [Model manifest reference](docs/model-manifest.md) — every `model.yaml` field and the decoders
- [Simulation input data](docs/simulation-data.md) — terrain and land-cover rasters for real areas
- [Fire evolution model analysis](docs/fire-evolution-analysis.md) — how the delivered model works

## Quick start

```sh
docker compose up --build -d
```

Model weights are not part of the repository: put each model in its own folder
under `models/` with a `model.yaml` (see the user guide, section 2).

- App: http://localhost:8080
- API: http://localhost:8080/api/health (proxied) or http://localhost:8000/api/health
- MinIO console: http://localhost:9001

The default stack is CPU-only and runs on a laptop with no GPU. For NVIDIA GPU
inference, add the overlay:

```sh
docker compose -f compose.yaml -f compose.gpu.yaml up
```

The overlay gives a worker access to the GPU, but the image still ships the CPU
builds of ONNX Runtime and PyTorch, so inference runs on the CPU for now.

Configuration is via environment variables only; every variable is documented in
[.env.example](.env.example) (copy it to `.env` to change anything). When `DRYADS_API_TOKEN` is unset the API is open
to anyone who can reach the server; set it to require a shared bearer token.

The application makes no outbound network calls at runtime beyond the sources
you configure. It runs fully air-gapped.

## Development

```sh
make up       # docker compose up --build
make test     # backend test suite (runs in Docker)
make check    # ruff + mypy --strict (backend), eslint + tsc (frontend)
make down     # stop and remove containers
```
