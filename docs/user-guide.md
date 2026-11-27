---
title: Dryads Models
subtitle: User Guide
scope: Operation of the fire and smoke detection, waste detection and fire evolution models with the Dryads Companion App
organisation: Dryads project
version: 1.0
date: 26 November 2026
---

# Document information

| | |
|---|---|
| Title | Dryads Models — User Guide |
| Version | 1.0 |
| Date | 26 November 2026 |
| Subject | Installation and operation of the models produced by the Dryads project |
| Supporting software | Dryads Companion App, version 0.1.0 |
| Intended readership | Persons who install the models and operate them |

# 1. Introduction

## 1.1 Purpose

This guide describes how the models produced by the Dryads project are
installed and operated. It is the official user documentation of those models.

## 1.2 Scope

The guide covers four models:

| Model | Function | Operated on the page |
|---|---|---|
| Fire and smoke detection | Locates smoke plumes and open flame in imagery | Analyze, Monitor |
| Waste detection, close range | Locates and classifies waste in imagery acquired at close range; four classes | Analyze, Monitor |
| Waste detection, long range | Locates waste in imagery acquired from a distance; one class | Analyze, Monitor |
| Fire evolution | Simulates the spread of a fire over terrain | Simulate |

The models are operated by means of the Dryads Companion App. The application
is not itself a model. It is supporting software, provided so that the models
can be loaded, executed and evaluated without the need to write code.

## 1.3 The Dryads Companion App

The application is a web application that executes entirely on the host on
which it is installed. It makes no outbound network connection, unless an
external map background is configured (Section 8).

The application presents five pages:

| Page | Function |
|---|---|
| Analyze | Execution of a detection model on an image, a video or an archive of images |
| Monitor | Execution of a detection model on a live video stream |
| Simulate | Execution of the fire evolution model |
| Models | Listing of the installed models and of any model that could not be loaded |
| Jobs | Listing, reopening and deletion of all executions |

# 2. Installation

## 2.1 Requirements

| Item | Requirement |
|---|---|
| Software | Docker, with the Compose plugin |
| Disk space | Approximately 6 GB for the container images |
| Memory | 4 GB available |
| Graphics processor | Not required |

## 2.2 Starting the application

The application is started from the root directory of its repository:

```sh
docker compose up --build -d
```

The first start builds the container images and takes several minutes. The
following access points are then available on the host:

| Access point | Address |
|---|---|
| Application | `http://localhost:8080` |
| Status of the application | `http://localhost:8080/api/health` |
| Reference of the programming interface | `http://localhost:8000/docs` |
| Object storage console | `http://localhost:9001` (user `dryads`, password `dryads-minio`) |

The indicator at the upper right of the application reads *online* when the
application is operational.

The model files are not part of the application repository. Until a model has
been installed (Section 3), each page states that no model is available.

## 2.3 Administration

| Command | Effect |
|---|---|
| `docker compose ps` | Lists the running services |
| `docker compose logs -f` | Displays the service logs |
| `docker compose down` | Stops the application; uploaded files and results are retained |
| `docker compose down -v` | Stops the application and deletes all uploaded files and results |
| `docker compose up --build -d` | Rebuilds and restarts the application after a change |

A restart of the application interrupts every execution in progress, whether
an analysis, a simulation or a monitoring session. An interrupted execution is
not resumed and remains marked as *running*. It is to be deleted on the Jobs
page and started again.

# 3. Installation of models

## 3.1 Location of the models

Each model is held in a directory of its own inside the directory `models/` at
the root of the application repository. The directory is made available to the
application in read-only mode. Model files are not placed under version
control.

```
models/
├── fire-smoke-yolov4/
│   ├── model.yaml
│   └── model.onnx
├── waste-close/
│   ├── model.yaml
│   └── waste-close.onnx
├── waste-far/
│   ├── model.yaml
│   └── waste-far.onnx
└── fire-evolution-hybrid/
    ├── model.yaml
    ├── best.pt
    ├── run_metadata.json
    └── preprocess_spec.json
```

Each directory must contain a manifest named exactly `model.yaml`, which
describes the model to the application, together with the model file or files
to which the manifest refers. The model file may bear any name. A directory
without a manifest is not loaded and is reported on the Models page.

A different location for the models is selected by changing the left-hand side
of the two entries `./models:/models:ro` in the file `compose.yaml`.

## 3.2 The Models page

The Models page presents one card for each installed model, stating its name,
identifier and version, its function, its classes, the metrics declared by its
authors, and its citation. A directory that could not be loaded is
listed at the head of the page together with the reason. The control **Rescan
folder** causes the directory `models/` to be read again on demand.

## 3.3 Installation of a detection model

1. Export the model to the ONNX format.
2. Create a directory inside `models/`. The name of the directory is free; the
   identity of the model is the field `id` of the manifest.
3. Place the ONNX file in the directory.
4. Create the manifest `model.yaml` in the directory. The following manifest is
   suitable as a starting point for a model of the YOLOv8 or YOLOv9 family:

   ```yaml
   id: waste-far                  # lower-case letters, digits and hyphens; unique
   name: Waste detection (long range)
   version: 1.0.0
   description: Detects waste in RGB imagery taken from a distance.
   task: detect
   modality: image

   runtime:
     format: onnx
     file: waste-far.onnx         # the model file in this directory
     providers: [CPUExecutionProvider]

   input:
     width: 640                   # the size at which the model was exported
     height: 640
     layout: NCHW
     color: RGB
     letterbox: true              # false = resize without padding
     pad_value: 114
     scale: 0.003921568627451     # 1/255
     mean: [0.0, 0.0, 0.0]
     std:  [1.0, 1.0, 1.0]

   output:
     decoder: yolo_v8             # see the table below
     nms:
       iou: 0.45
       conf: 0.25                 # initial position of the confidence control
       class_agnostic: false
       max_det: 300

   classes:                       # in the order used in training
     0: waste
   ```

5. Open the Models page and verify that the model is listed.

The application detects a new directory within a few seconds; a restart is not
required. Subsequent changes to a manifest, for example to a class name, take
effect in the same manner.

**Determination of the input and output shapes.** Where the shapes are not
known, they can be read from the ONNX file as follows, with the path adjusted
to the model concerned:

```sh
docker compose run --rm --no-deps api python -c "
import onnxruntime as ort
s = ort.InferenceSession('/models/waste-far/waste-far.onnx',
                         providers=['CPUExecutionProvider'])
for i in s.get_inputs():  print('input ', i.shape)
for o in s.get_outputs(): print('output', o.shape)"
```

An input of `[1, 3, 640, 640]` corresponds to `width: 640`, `height: 640` and
`layout: NCHW`. An output of `[1, 8, 8400]` is the `yolo_v8` layout with four
classes (8 − 4); an output of `[1, 5, 8400]` is the same layout with one
class.

The class names and their order and the preparation of the input (channel
order, scaling, letterboxing) are not recorded in an ONNX file. They are to be
obtained from the party that trained the model. The number of
entries under `classes` must equal the number of classes of the model.

**Selection of the decoder.** The field `output.decoder` must correspond to the
output of the model:

| Decoder | Applicable output |
|---|---|
| `yolo_v8` | `[1, 4 + N, anchors]`: YOLOv8 and YOLOv9 exports |
| `yolo_v5` | `[1, anchors, 5 + N]` with an objectness score: YOLOv5 and YOLOv7 exports |
| `yolo_v4` | Two tensors, boxes `[1, n, 1, 4]` and scores `[1, n, N]`: Darknet conversions |
| `raw_boxes` | `[n, 6]`: rows of x1, y1, x2, y2, confidence, class, already filtered |
| `custom` | Any other output, by means of a file `decoder.py` supplied in the model directory |

The complete reference of the manifest is the file `docs/model-manifest.md` of
the application repository.

## 3.4 Installation of the fire evolution model

The model consists of three files: the weights `best.pt`, and the accompanying
files `run_metadata.json` and `preprocess_spec.json`. The three files are
placed in one directory together with the following manifest:

```yaml
id: fire-evolution-hybrid
name: Fire evolution (hybrid physics + transformer)
version: 1.0.0
task: simulate
modality: geospatial

runtime:
  format: torch_pickle
  file: best.pt

simulation:
  kind: hybrid_increment_transformer
```

Only this model architecture is supported for simulation. A further
checkpoint of the same architecture can be installed as a second directory
under a different identifier.

## 3.5 Verification from the command line

A detection model can be executed on a single image without the use of the
application pages:

```sh
docker compose run --rm --no-deps api dryads infer --model waste-far --input /data/image.jpg
```

The path `/data` refers to the directory `data/` of the repository, in which
the image is to be placed beforehand.

# 4. Analysis of images and video

*Applicable models: fire and smoke detection; waste detection.*

## 4.1 Procedure

1. Open the **Analyze** page.
2. Select the source: one image, one video, or one ZIP archive of images. For
   a video, state the frame interval; an interval of 15 analyses one frame in
   fifteen.
3. Select the model. Its classes are displayed beneath the selection.
4. Select **Run analysis**. The file is transferred, after which progress is
   displayed until completion. **Cancel** ends the analysis.

While the analysis is in progress, a live view beneath the progress indicator
shows the frame currently being analysed, with its detections drawn on it.

Accepted formats are JPEG, PNG, BMP, TIFF and WebP for images, and MP4, MOV,
AVI, MKV, WebM and M4V for video. No limit is imposed on the size of the file.

## 4.2 Results

On completion the results are presented with the following controls:

| Control | Function |
|---|---|
| Confidence | Hides detections below the selected confidence. All detections of confidence 0.05 or above are stored, so that the threshold can be changed without repeating the analysis. |
| Classes | Shows or hides the detections of a class |
| Frame selector | Moves between the frames of a video or the images of an archive, by the slider, the adjacent buttons or the left and right arrow keys |
| Detection list | Lists the detections of the current frame; selecting an entry highlights its box, and selecting a box highlights its entry |
| Export | Saves the detections that satisfy the current confidence and class selection |
| Frames, Video | For a video source, switches between the analysed frames and the annotated video (Section 4.3) |
| Video ↓ | For a video source, saves the annotated video |
| New analysis | Returns to the start of the page; the completed analysis is retained |

The current analysis is retained for as long as the browser tab remains open.
Earlier analyses are reopened from the Jobs page (Section 7).

## 4.3 Annotated video

For a video source, the analysis additionally produces one annotated video of
the entire source (H.264, MP4), which is played on the page in the **Video**
view and saved by the control **Video ↓**.

The annotated video contains every frame of the source at its original frame
rate. Detections are drawn at the default confidence of the model. On the
frames between two analysed frames, the detections of the preceding analysed
frame are retained. The confidence and class controls apply to the Frames view
and to the exports; they do not alter the annotated video.

## 4.4 Export formats

| Format | Content |
|---|---|
| COCO | One JSON file in the COCO format, with the sections `images`, `annotations` and `categories` |
| YOLO | One ZIP archive containing `classes.txt` and one label file per image or video frame |
| CSV | One row per detection: frame, file, class, confidence, box corners and time |
| GeoJSON | One GeoJSON FeatureCollection, with the box held in the properties of each feature |

# 5. Monitoring of a live video stream

*Applicable models: fire and smoke detection; waste detection.*

## 5.1 Procedure

1. Open the **Monitor** page.
2. Enter the address of the stream (RTSP or RTMP), for example
   `rtsp://192.168.1.50:554/stream1`.
3. Select the model.
4. Select **Start monitoring**.

The address must be reachable from within the application. The address
`localhost` refers to the application itself and not to the operator's
computer.

For the purpose of testing without a camera, a video file can be published to
the stream relay included with the application, and the relay monitored by its
internal address:

```sh
ffmpeg -re -stream_loop -1 -i clip.mp4 -c copy -f rtsp rtsp://localhost:8554/test
# address to be monitored:  rtsp://mediamtx:8554/test
```

## 5.2 Display

The page displays the stream with the detections drawn on it, the list of
current detections, an event log, and a state indicator:

| State | Meaning |
|---|---|
| IDLE | No detection. The model is applied to one frame in fifteen. |
| SUSPECT | A detection has occurred. The model is applied to every frame. |
| CONFIRMED | Detections have occurred in three of the last five analysed frames. The stream is recorded. |

The state returns to IDLE after ten consecutive analysed frames without a
detection.

The display follows the stream in real time. Where the model cannot be applied
at the frame rate of the stream — which is usual on a CPU once every frame is
being analysed — intermediate frames are omitted, so that the display, the
state indicator and the detections remain within approximately one second of
the stream.

## 5.3 Recorded clips

Each CONFIRMED period is saved as a video clip (H.264, MP4) with the
detections drawn on it. The clip becomes available on the page when the period
ends and can be played there. Because intermediate frames may have been
omitted, a clip may contain fewer frames per second than the stream; it plays
at real speed.

## 5.4 Ending a monitoring session

| Control | Effect |
|---|---|
| Detach | Leaves the monitoring in operation and returns to the start of the page. The session is reopened from the Jobs page. |
| Stop | Ends the monitoring and deletes its recorded clips. Clips that are to be kept must be saved beforehand. |

Where the camera closes the stream, the monitoring ends within a few seconds.
Where the camera ceases to transmit without closing the stream, the monitoring
ends with a stream error. Both outcomes are shown on the Jobs page.

# 6. Simulation of fire evolution

*Applicable model: fire evolution.*

## 6.1 Procedure

1. Open the **Simulate** page. The area within the dashed outline is the
   raster coverage (Section 6.3).
2. Select the ignition location on the map, within the outline.
3. Enter the weather conditions: temperature in degrees Celsius, relative
   humidity in per cent, wind speed in kilometres per hour, and the direction
   from which the wind blows in degrees (270 denotes a wind from the west).
4. Enter the duration of the simulation in hours, to a maximum of 24, and the
   interval in minutes at which the burned area is to be reported.
5. Select **Run simulation**.

Progress and elapsed time are displayed until completion. On a CPU a
simulation may take several minutes. The page may be left and reopened in the
meantime. **Cancel** ends the simulation.

## 6.2 Results

On completion the page presents:

- the burned area at each reporting interval, drawn on the map and coloured
  from red for the earliest, through orange and yellow, to blue for the
  latest;
- a timeline by which the progression can be stepped or played, with the time
  after ignition and the burned area in square kilometres;
- one GeoTIFF raster of the burned area for each reporting interval, for use
  in a geographic information system.

## 6.3 Raster coverage

The dashed outline on the map is the raster coverage: the area for which
terrain data is available to the application. An ignition location outside the
outline is not accepted.

**Necessity.** The model requires the elevation and the land cover of every
cell surrounding the ignition location. Each simulation covers a square of
3 km × 3 km centred on the ignition location, on a grid of 20 m cells
(150 × 150 cells).

**Extent.** The application reads the terrain from two files held locally and
does not retrieve terrain data from external services. The coverage is the
area common to the two files and is therefore determined by the files
supplied.

**Demonstration terrain.** The application is supplied with two demonstration
files so that a simulation can be run immediately after installation:

| Property | `data/demo/dem.tif` | `data/demo/landcover.tif` |
|---|---|---|
| Content | Elevation, 183 m to 971 m | Land-cover classes 4, 5 and 6 |
| Extent | Longitude 23.59° E to 23.81° E, latitude 37.89° N to 38.11° N (approximately 19 km × 24 km) | Identical |
| Dimensions | 220 × 220 pixels at 0.001° (approximately 90 m to 110 m) | Identical |
| Coordinate system | WGS84 (EPSG:4326) | Identical |

The demonstration files are synthetic. They do not represent the actual
terrain at that location, and results obtained with them are not valid for any
real place.

## 6.4 Requirements for terrain files

| Requirement | Elevation | Land cover |
|---|---|---|
| File format | Single-band GeoTIFF | Single-band GeoTIFF |
| Values | Metres above sea level | Sentinel-2 SCL class codes; classes 2, 4 (vegetation), 5 (not vegetated), 6 (water), 7, 8 and 10 are recognised |
| Coordinate system | Any, provided that it is declared in the file | Any, provided that it is declared in the file |
| Resolution | Any; 30 m or finer is appropriate to the 20 m grid | Any; 20 m corresponds to the training data |
| Missing data | To be marked with the nodata value of the file | To be marked with the nodata value of the file |

The following rules apply:

- The two files need not share an extent, a resolution or a coordinate system.
  The coverage is the intersection of their bounding boxes.
- Each grid cell takes the value of the nearest raster pixel. No interpolation
  is performed.
- The simulated area extends 1.5 km from the ignition location in every
  direction. Cells that fall outside a file, or on nodata, are assigned the
  median of the remaining cells. If more than half of the simulated area is
  missing in either file, the simulation is rejected. For reliable results the
  files should extend at least 1.5 km beyond the area of interest.
- One elevation file and one land-cover file are in use at any time. Several
  regions are served either by merging their files or by changing the two
  settings given in Section 6.5.
- Where no map background is configured, the terrain image displayed within
  the outline is rendered from the same two files.

## 6.5 Use of other terrain

The two files are placed in the directory `data/` of the repository, and the
application is directed to them in the file `.env`:

```sh
DRYADS_DEM_PATH=/data/my-area/dem.tif
DRYADS_LANDCOVER_PATH=/data/my-area/landcover.tif
```

The change takes effect after `docker compose up -d`. The outline on the
Simulate page then shows the new coverage. Sources of suitable data, and the
mapping of other land-cover products to the SCL class codes, are described in
the file `docs/simulation-data.md` of the application repository.

# 7. Management of executions

The **Jobs** page lists every analysis, monitoring session and simulation held
by the application, the most recent first, with its model, source, status and
duration. The list is refreshed automatically while an execution is in
progress. The controls at the upper right restrict the list by status.

| Action | Effect |
|---|---|
| Open | Displays the execution on the page on which it was started: the results of an analysis, the live display of a monitoring session, or the map of a simulation |
| Delete | Removes a completed execution together with its images, clips and rasters, after confirmation |
| Stop | Ends an execution in progress and removes it, after confirmation |
| Show error | Displays the reason for which an execution failed |

An execution that was in progress when the application was restarted remains
marked as *running* although it is no longer being processed. Such an
execution is to be deleted and started again.

# 8. Configuration

The application is configured by environment variables, set in a file named
`.env` at the root of the repository. The file `.env.example` documents every
variable and serves as the template. A change takes effect after
`docker compose up -d`.

| Variable | Function |
|---|---|
| `DRYADS_S3_PUBLIC_ENDPOINT` | Optional. By default the browser retrieves images, video and rasters through the address of the application itself, and no setting is required. Where this variable is set, the browser is instead directed to the object storage at the given address, which must then be reachable from every browser in use. |
| `DRYADS_API_TOKEN` | Optional access token. Where it is not set, the application is accessible to any party that can reach the host. Where it is set, the application requests the token once in each browser. |
| `DRYADS_BASEMAP_URL` | Optional address of a map tile service used as the map background, for example `https://tile.openstreetmap.org/{z}/{x}/{y}.png`. Where it is set, the operator's browser retrieves map tiles from that service. A background can also be set for a single browser by the field on each map. |
| `DRYADS_DEM_PATH`, `DRYADS_LANDCOVER_PATH` | Terrain files for the simulation (Section 6.5) |

**Graphics processors.** A processing service with access to NVIDIA graphics
processors is added as follows; the NVIDIA container toolkit is required:

```sh
docker compose -f compose.yaml -f compose.gpu.yaml up -d
```

At present the container image contains the CPU builds of the inference
libraries. The models are therefore executed on the CPU also where this
service is in use.

# 9. Fault resolution

| Observation | Cause and remedy |
|---|---|
| No model is offered for selection | The directory `models/` is empty or the model was not loaded. The Models page states the reason. |
| A model is listed but returns no detections, or misplaced boxes | The manifest does not correspond to the model. The fields `input` (size, `color`, `scale`, `letterbox`) and `output.decoder` are to be verified with the party that exported the model. |
| Detections bear the names `class_0`, `class_1` and so on | The manifest contains substitute class names. The actual names are to be entered under `classes` in the manifest of the model. |
| Results are listed but images, video or downloads do not load | `DRYADS_S3_PUBLIC_ENDPOINT` is set to an address that the browser cannot reach. The variable is to be removed from the file `.env`, so that files are retrieved through the address of the application, and the application restarted. |
| The status indicator reads *offline* | A service is not running. Consult `docker compose ps` and `docker compose logs api`. |
| An execution does not start | The processing service is not running or is occupied. Consult `docker compose logs worker-cpu`. Four executions are processed concurrently; a monitoring session occupies one of them for its duration. |
| An execution is marked *running* without activity | The execution was interrupted by a restart. It is to be deleted on the Jobs page and started again. |
| Monitoring reports that the stream cannot be opened | The address is not reachable from within the application. The address `localhost` is not to be used; the network address of the camera, or `mediamtx:8554` for the included relay, is to be used. |
| A recorded clip reports that no video with a supported format was found | The clip was recorded by an earlier version of the application in a format not supported by browsers. It can be downloaded and played in a desktop media player. |
| The ignition location is not accepted | The location lies outside the raster coverage. |
| The Simulate page reports that no rasters are configured | `DRYADS_DEM_PATH` or `DRYADS_LANDCOVER_PATH` refers to a file that does not exist. Paths begin with `/data/`. |
| The application does not start because a port is in use | Another program occupies port 8080, 8000, 9000, 9001 or 8554. The left-hand number of the corresponding port entry in `compose.yaml` is to be changed. |
