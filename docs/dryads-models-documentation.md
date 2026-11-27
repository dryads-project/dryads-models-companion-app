---
title: Dryads Models
subtitle: Technical Documentation and Operating Manual
scope: Fire and smoke detection · Waste detection · Fire evolution
organisation: Dryads project
version: 1.0
date: 26 November 2026
---

# Document information

| | |
|---|---|
| Title | Dryads Models — Technical Documentation and Operating Manual |
| Version | 1.0 |
| Date | 26 November 2026 |
| Subject | The fire and smoke detection model, the waste detection models and the fire evolution model produced by the Dryads project |
| Supporting software | Dryads Companion App, version 0.1.0 |
| Intended readership | Technical staff who install, evaluate or operate the models |

# 1. Introduction

## 1.1 Purpose

This document is the official technical documentation of the models produced
by the Dryads project. It specifies each model — its function, interfaces,
input and output data, operating conditions and known limitations — and
describes the procedures by which the models are installed and operated.

## 1.2 Scope

The subject of this document is the set of four models listed in Section 2:

- one model for the detection of fire and smoke in imagery;
- two models for the detection of waste in imagery;
- one model for the simulation of fire evolution over terrain.

The Dryads Companion App is described in Sections 6 to 10. The application is
not itself a model. It is supporting software, provided so that the models can
be loaded, executed and evaluated without the need to write code. All
references to the application in this document are made in that capacity.

## 1.3 Structure of the document

| Sections | Content |
|---|---|
| 2 | Summary of the models |
| 3 to 5 | Technical specification of each model |
| 6 | The Dryads Companion App: role, requirements and installation |
| 7 | Installation and registration of models |
| 8 | Operating procedures |
| 9 and 10 | Configuration and fault resolution |
| Annexes | Model manifests and export formats |

## 1.4 Terms and abbreviations

| Term | Meaning |
|---|---|
| CRS | Coordinate reference system |
| DEM | Digital elevation model: a raster of terrain height |
| GeoTIFF | A raster image file carrying its geographic position |
| IoU | Intersection over union: the overlap between a predicted and a reference region, between 0 and 1 |
| Manifest | The file `model.yaml` that describes a model to the application |
| NMS | Non-maximum suppression: the removal of duplicate detections of one object |
| ONNX | Open Neural Network Exchange, a file format for trained models |
| RTSP, RTMP | Network protocols for live video streams |
| SCL | Scene Classification Layer of the Sentinel-2 satellite mission: a land-cover classification with numeric class codes |
| WGS84 | The geographic coordinate system of latitude and longitude (EPSG:4326) |

# 2. Summary of the models

| Model | Identifier | Function | Format | Size |
|---|---|---|---|---|
| Fire and smoke detection | `fire-smoke-yolov4` | Locates smoke and open flame in an image | ONNX | 255.9 MB |
| Waste detection, close range | `waste-close` | Locates and classifies waste in imagery acquired at close range | ONNX | 9.7 MB |
| Waste detection, long range | `waste-far` | Locates waste in imagery acquired from a distance | ONNX | 9.7 MB |
| Fire evolution | `fire-evolution-hybrid` | Simulates the spread of a fire over terrain under given weather | PyTorch | 10.4 MB |

The three detection models accept a single colour image and return a list of
detections. Each detection consists of a bounding box, a class and a
confidence value between 0 and 1. The fire evolution model accepts an ignition
location, terrain data and weather conditions, and returns the burned area at
successive times.

# 3. Fire and smoke detection model

## 3.1 Function

The model locates smoke plumes and open flame in colour (RGB) imagery. It is
applicable to still images, to recorded video and to live video streams.

## 3.2 Technical specification

| Property | Value |
|---|---|
| Identifier | `fire-smoke-yolov4` |
| Version | 1.0.0 |
| Architecture | YOLOv4 (Darknet), exported to ONNX |
| File | `model.onnx`, 255.9 MB |
| Input tensor | `input`, shape `[1, 3, 416, 416]`, 32-bit floating point |
| Output tensors | `boxes`, shape `[1, 10647, 1, 4]`; `confs`, shape `[1, 10647, 2]` |
| Classes | 0 = smoke, 1 = fire |
| Authors | SCAN Lab, NKUA |

## 3.3 Input

The source image is resized to 416 × 416 pixels without preservation of the
aspect ratio. Pixel values are arranged in RGB channel order and scaled by
1/255 to the range 0 to 1. No mean or standard-deviation normalisation is
applied.

## 3.4 Output

The model returns 10 647 candidate boxes. `boxes` holds the corner coordinates
of each candidate (x1, y1, x2, y2), normalised to the range 0 to 1 of the input
size. `confs` holds one score per class for each candidate. Candidates are
filtered by confidence and reduced by per-class non-maximum suppression at an
IoU threshold of 0.45, to a maximum of 300 detections per image. The resulting
boxes are expressed in pixels of the source image.

The default confidence threshold for display is 0.25.

## 3.5 Training data and reported performance

The model manifest declares the training dataset `dryads-fire-smoke-v1`,
comprising 19 979 samples. No accuracy figures (mAP@50, mAP@50–95) are
declared for this model.

## 3.6 Observed processing rate

On the 20-core CPU used for evaluation, one inference on a 1280 × 720 frame
took approximately 0.13 seconds, corresponding to approximately 7 frames per
second. This figure is indicative and depends on the hardware.

# 4. Waste detection models

Two models are provided. They share one architecture and one interface and
differ in the imagery for which they are intended and in the classes they
distinguish.

## 4.1 Common technical specification

| Property | Value |
|---|---|
| Architecture | YOLOv8/YOLOv9-family detector, exported to ONNX |
| Input tensor | `input`, shape `[1, 3, 640, 640]`, 32-bit floating point |
| Output tensor | `output`, shape `[1, 4 + N, 8400]`, where N is the number of classes |
| Version | 1.0.0 |

**Input.** The source image is resized to fit 640 × 640 pixels with
preservation of the aspect ratio; the remainder is padded with the value 114
(letterboxing). Pixel values are arranged in RGB channel order and scaled by
1/255.

**Output.** The model returns 8 400 candidates. For each candidate the first
four values are the box centre, width and height (cx, cy, w, h) in pixels of
the 640 × 640 input, and the remaining N values are the class scores in the
range 0 to 1. Candidates are filtered by confidence and reduced by per-class
non-maximum suppression at an IoU threshold of 0.45, to a maximum of 300
detections per image. The default confidence threshold for display is 0.25.

The tensor shapes above were read from the model files. The preprocessing
stated above is the standard for this family of exports and is the
configuration under which the models are registered; it is not recorded in
the model files themselves.

## 4.2 Waste detection, close range

| Property | Value |
|---|---|
| Identifier | `waste-close` |
| Intended imagery | Colour imagery acquired at close range |
| File | `waste-close.onnx`, 9.7 MB |
| Output tensor | `[1, 8, 8400]` — four classes |
| Classes | 0 = plastic, 1 = glass, 2 = paper, 3 = wood |

## 4.3 Waste detection, long range

| Property | Value |
|---|---|
| Identifier | `waste-far` |
| Intended imagery | Colour imagery acquired from a distance |
| File | `waste-far.onnx`, 9.7 MB |
| Output tensor | `[1, 5, 8400]` — one class |
| Classes | 0 = waste |

## 4.4 Training data and reported performance

No training dataset and no accuracy figures are declared for the waste
detection models.

# 5. Fire evolution model

## 5.1 Function

The model simulates the spread of a fire from a given ignition location, over
real terrain and under given weather conditions. Its result is the burned area
at successive times after ignition.

## 5.2 Composition

The model is a hybrid system of two coupled components:

1. **A physics component.** A level-set fire-spread simulator operating on a
   grid of 20 m cells with a time step of 5 minutes. It has no learned
   parameters. The rate of spread is computed from wind speed and direction,
   land cover, terrain slope, temperature and humidity.
2. **A learned component.** A spatio-temporal transformer network operating on
   a grid of 100 m cells. It predicts the area newly burned at two future
   times. The network comprises a spatial encoder, a temporal encoder and a
   causal decoder, with 2 596 609 parameters.

The file `best.pt` contains the weights of the learned component only. Two
accompanying files are required: `run_metadata.json`, which defines the
network architecture, and `preprocess_spec.json`, which holds the
normalisation constants.

## 5.3 Technical specification

| Property | Value |
|---|---|
| Identifier | `fire-evolution-hybrid` |
| Version | 1.0.0 |
| Files | `best.pt` (10.4 MB), `run_metadata.json`, `preprocess_spec.json` |
| Simulated area | 3 km × 3 km square centred on the ignition location |
| Physics grid | 150 × 150 cells of 20 m |
| Learned-component grid | 30 × 30 cells of 100 m |
| Grid construction | Cells laid out in EPSG:3857; cell centres reported in WGS84 |
| Physics time step | 5 minutes |
| History supplied to the network | Two frames, at 30 and 60 minutes after the start of a cycle |
| Prediction horizons | 60 and 120 minutes after the last history frame |
| Length of one cycle | 180 minutes |
| Mask threshold | 0.4 |
| Authors | SCAN Lab, NKUA |

## 5.4 Operating cycle

A simulation proceeds in cycles of 180 simulated minutes:

1. The physics component simulates the full cycle from the current fire state.
2. The fire state at 30 and 60 minutes is aggregated from the 20 m grid to the
   100 m grid and supplied to the network, together with the weather expected
   at the prediction horizons.
3. The network predicts the newly burned area at the first horizon. This is
   combined with the physics result by union.
4. The physics component is restarted from the combined state and run to the
   second horizon.
5. The network predicts the second horizon, taking the combined first-horizon
   state as its preceding state. The results are again combined.
6. The combined state at the end of the cycle is the starting state of the
   next cycle.

Simulations longer than 180 minutes are obtained by repetition of the cycle.

## 5.5 Input data

| Input | Description | Origin |
|---|---|---|
| Ignition | A point or polygon in WGS84 | Supplied by the operator |
| Elevation | Terrain height in metres | Raster file (Section 5.8) |
| Land cover | Sentinel-2 SCL class codes | Raster file (Section 5.8) |
| Temperature | Degrees Celsius | Supplied by the operator |
| Relative humidity | Per cent | Supplied by the operator |
| Wind speed | Kilometres per hour | Supplied by the operator |
| Wind direction | Degrees from north, direction from which the wind blows | Supplied by the operator |

The network receives 14 input channels per history frame: seven binary
land-cover channels (SCL classes 2, 4, 5, 6, 7, 8 and 10), normalised
elevation, normalised temperature, humidity and wind speed, the sine and
cosine of the wind direction, and the binary burned mask.

Elevation and the three scalar weather variables are clipped to a fixed range
and standardised with constants fixed at training time:

| Variable | Clipping range | Mean | Standard deviation |
|---|---|---|---|
| Elevation (m) | 16.8 to 1334.3 | 434.34 | 251.00 |
| Temperature (°C) | 16.5 to 40.8 | 27.04 | 5.38 |
| Relative humidity (%) | 15.16 to 81.91 | 46.56 | 17.80 |
| Wind speed | 0.04 to 37.08 | 9.47 | 7.66 |

Values outside a clipping range are treated as the nearest limit. Conditions
well outside these ranges lie outside the conditions represented in training.

In the physics component, land cover determines the fuel factor applied to the
rate of spread: 1.0 for vegetation (class 4), 0.5 for non-vegetated ground
(class 5), 0.0 for water (class 6) and 0.25 for any other class.

## 5.6 Output data

The network returns, for each of the two horizons, the probability that each
100 m cell is newly burned in that interval. The probabilities are accumulated
onto the preceding burned state and converted to a binary mask at the
threshold 0.4.

The result of a simulation is a sequence of binary burned-area masks on the
20 m grid. When the model is run through the Companion App, each mask is
provided in two forms:

- a GeoTIFF raster, which is the primary scientific output;
- a polygon in WGS84, with the time after ignition and the burned area in
  square kilometres.

## 5.7 Reported performance

The following figures accompany the model checkpoint. They refer to the
learned component, evaluated at the mask threshold 0.4 in free-running
prediction over two horizons.

| Quantity | Precision | Recall | IoU |
|---|---|---|---|
| Newly burned area per horizon (test set) | 0.384 | 0.591 | 0.299 |
| Accumulated burned area (test set) | 0.921 | 0.964 | 0.891 |

The checkpoint was selected at training epoch 89 on the IoU of the newly
burned area on the validation set, where the value was 0.271.

## 5.8 Terrain data requirements

The model requires the elevation and the land cover of every cell of the
3 km × 3 km simulated area. Both are read from raster files held locally. No
terrain or weather data is retrieved from external services during operation.

| Requirement | Elevation | Land cover |
|---|---|---|
| File format | Single-band GeoTIFF | Single-band GeoTIFF |
| Values | Metres above sea level | Sentinel-2 SCL class codes; classes 2, 4, 5, 6, 7, 8 and 10 are recognised |
| CRS | Any, provided that it is declared in the file | Any, provided that it is declared in the file |
| Resolution | Any; 30 m or finer is appropriate to the 20 m grid | Any; 20 m corresponds to the training data |
| Missing data | To be marked with the nodata value of the file | To be marked with the nodata value of the file |

The following rules apply:

- The two files need not share an extent, a resolution or a CRS. The area in
  which simulations can be started (the **raster coverage**) is the
  intersection of their bounding boxes.
- Each grid cell takes the value of the nearest raster pixel. No interpolation
  is performed.
- The simulated area extends 1.5 km from the ignition location in every
  direction. Cells that fall outside a file, or on nodata, are assigned the
  median of the remaining cells. If more than half of the simulated area is
  missing in either file, the simulation is rejected. For reliable results the
  files should extend at least 1.5 km beyond the area of interest.
- One elevation file and one land-cover file are in use at any time.

Suitable public sources are the Copernicus DEM (GLO-30) for elevation and the
Sentinel-2 Scene Classification Layer for land cover. Other land-cover
products, such as CORINE Land Cover, may be used after their classes have been
mapped to the SCL codes.

**Demonstration terrain.** The Companion App is supplied with two
demonstration files so that a simulation can be run immediately after
installation:

| Property | `data/demo/dem.tif` | `data/demo/landcover.tif` |
|---|---|---|
| Content | Elevation, 183 m to 971 m | Land-cover classes 4, 5 and 6 |
| Extent | Longitude 23.59° E to 23.81° E, latitude 37.89° N to 38.11° N (approximately 19 km × 24 km) | Identical |
| Dimensions | 220 × 220 pixels at 0.001° (approximately 90 m to 110 m) | Identical |
| CRS | WGS84 (EPSG:4326) | Identical |

The demonstration files are synthetic. They do not represent the actual
terrain at that location, and results obtained with them are not valid for any
real place.

## 5.9 Limitations

- The simulated area is fixed at 3 km × 3 km. A fire that reaches the boundary
  of the area is not followed beyond it.
- The learned component was trained for two prediction horizons of
  approximately one hour each.
- In the Companion App, weather conditions are entered as constant values for
  the duration of a simulation. The programming interface additionally accepts
  a series of values over time.

# 6. The Dryads Companion App

## 6.1 Role

The Dryads Companion App is a web application through which the models
described in Sections 3 to 5 are loaded and operated. It executes entirely on
the host on which it is installed and makes no outbound network connection,
unless the operator configures an external map background (Section 9).

The application presents five pages:

| Page | Function |
|---|---|
| Analyze | Execution of a detection model on an image, a video or an archive of images |
| Monitor | Execution of a detection model on a live video stream |
| Simulate | Execution of the fire evolution model |
| Models | Listing of the installed models and of any model that could not be loaded |
| Jobs | Listing, reopening and deletion of all executions |

## 6.2 Requirements

| Item | Requirement |
|---|---|
| Software | Docker, with the Compose plugin |
| Disk space | Approximately 6 GB for the container images |
| Memory | 4 GB available |
| Graphics processor | Not required; all models execute on the CPU |

## 6.3 Installation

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
| Object storage console | `http://localhost:9001` |

The indicator at the upper right of the application reads *online* when the
application is operational.

The model files are not part of the application repository and are installed
separately, as described in Section 7.

## 6.4 Administration

| Command | Effect |
|---|---|
| `docker compose ps` | Lists the running services |
| `docker compose logs -f` | Displays the service logs |
| `docker compose down` | Stops the application; uploaded files and results are retained |
| `docker compose down -v` | Stops the application and deletes all uploaded files and results |

A restart of the application interrupts every execution in progress. An
interrupted execution is not resumed and remains marked as *running*. It is to
be deleted on the Jobs page and started again.

# 7. Installation and registration of models

## 7.1 Location

Each model is held in a directory of its own inside the directory `models/` at
the root of the application repository. The directory contains the model file
or files and a manifest named `model.yaml`.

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

## 7.2 The manifest

The manifest declares the identity of the model, the file that contains it,
the preparation of its input, the interpretation of its output and its
classes. The manifests of the four models are reproduced in Annex A.
The complete reference of the manifest is the file `docs/model-manifest.md` of
the application repository.

The interpretation of the output of a detection model is selected by the
field `output.decoder`:

| Decoder | Applicable output |
|---|---|
| `yolo_v8` | `[1, 4 + N, anchors]`: YOLOv8 and YOLOv9 exports |
| `yolo_v5` | `[1, anchors, 5 + N]` with an objectness score: YOLOv5 and YOLOv7 exports |
| `yolo_v4` | Two tensors, boxes `[1, n, 1, 4]` and scores `[1, n, N]`: Darknet conversions |
| `raw_boxes` | `[n, 6]`: rows of x1, y1, x2, y2, confidence, class, already filtered |
| `custom` | Any other output, by means of a decoding function supplied with the model |

## 7.3 Procedure

1. Create a directory inside `models/`.
2. Place the model file or files in the directory.
3. Create the manifest `model.yaml` in the directory.
4. Open the Models page of the application.

The application detects a new or modified model directory within a few
seconds. A restart is not required.

## 7.4 Verification

The Models page presents one card for each registered model, stating its
identity, classes, declared metrics and citation. A model directory
that could not be registered is listed at the head of the page together with
the reason, for example a missing model file, an unrecognised field or a
duplicate identifier.

The shapes of the input and output of an ONNX model can be read from the file
as follows, with the path adjusted to the model concerned:

```sh
docker compose run --rm --no-deps api python -c "
import onnxruntime as ort
s = ort.InferenceSession('/models/waste-far/waste-far.onnx',
                         providers=['CPUExecutionProvider'])
for i in s.get_inputs():  print('input ', i.shape)
for o in s.get_outputs(): print('output', o.shape)"
```

The class names and the preparation of the input are not
recorded in an ONNX file and are to be obtained from the party that trained
the model.

# 8. Operating procedures

## 8.1 Analysis of images and video

*Applicable models: fire and smoke detection; waste detection.*

1. Open the **Analyze** page.
2. Select the source: one image, one video, or one ZIP archive of images.
   For a video, state the frame interval; an interval of 15 analyses one frame
   in fifteen.
3. Select the model.
4. Select **Run analysis**. Progress is displayed until completion, together
   with a live view of the frame being analysed and its detections.

Accepted formats are JPEG, PNG, BMP, TIFF and WebP for images, and MP4, MOV,
AVI, MKV, WebM and M4V for video.

On completion the results are presented with the following controls:

| Control | Function |
|---|---|
| Confidence | Hides detections below the selected confidence. All detections of confidence 0.05 or above are stored, so that the threshold can be changed without repeating the analysis. |
| Classes | Shows or hides the detections of a class |
| Frame selector | Moves between the frames of a video or the images of an archive |
| Detection list | Lists the detections of the current frame; selecting an entry highlights its box |
| Export | Saves the detections that satisfy the current confidence and class selection (Annex B) |
| Video | For a video source, plays and saves an annotated video of the entire source (H.264, MP4), with detections drawn at the default confidence of the model |

## 8.2 Monitoring of a live video stream

*Applicable models: fire and smoke detection; waste detection.*

1. Open the **Monitor** page.
2. Enter the address of the stream (RTSP or RTMP).
3. Select the model.
4. Select **Start monitoring**.

The address must be reachable from the application host. The address
`localhost` refers to the application itself and not to the operator's
computer.

The page displays the stream with the detections drawn on it, and a state
indicator:

| State | Meaning |
|---|---|
| IDLE | No detection. The model is applied to one frame in fifteen. |
| SUSPECT | A detection has occurred. The model is applied to every frame. |
| CONFIRMED | Detections have occurred in three of the last five analysed frames. The stream is recorded. |

The state returns to IDLE after ten consecutive analysed frames without a
detection. Each CONFIRMED period is saved as a video clip (H.264, MP4) with
the detections drawn on it, and becomes available on the page when the period
ends.

The display follows the stream in real time. Where the model cannot be applied
at the frame rate of the stream, intermediate frames are omitted so that the
display, the state indicator and the recorded clips do not fall behind the
stream. Recorded clips consequently contain fewer frames per second than the
stream, and play at real speed.

**Detach** leaves the monitoring in operation and returns to the start of the
page. **Stop** ends the monitoring and deletes its recorded clips.

## 8.3 Simulation of fire evolution

*Applicable model: fire evolution.*

1. Open the **Simulate** page. The area within the dashed outline is the
   raster coverage (Section 5.8).
2. Select the ignition location on the map, within the outline.
3. Enter the weather conditions: temperature, relative humidity, wind speed
   and the direction from which the wind blows (270 denotes a wind from the
   west).
4. Enter the duration of the simulation in hours, to a maximum of 24, and the
   interval in minutes at which the burned area is to be reported.
5. Select **Run simulation**. Progress and elapsed time are displayed until
   completion.

On completion the page presents:

- the burned area at each reporting interval, drawn on the map and coloured
  from red for the earliest to blue for the latest;
- a timeline by which the progression can be stepped or played, with the time
  after ignition and the burned area in square kilometres;
- one GeoTIFF raster of the burned area for each reporting interval.

## 8.4 Management of executions

The **Jobs** page lists every analysis, monitoring session and simulation held
by the application, with its model, source, status and duration.

| Action | Effect |
|---|---|
| Open | Displays the execution on the page on which it was started |
| Delete | Removes a completed execution together with its images, clips and rasters |
| Stop | Ends an execution in progress and removes it |
| Show error | Displays the reason for which an execution failed |

# 9. Configuration

The application is configured by environment variables, set in a file named
`.env` at the root of the repository. The file `.env.example` documents every
variable. A change takes effect after `docker compose up -d`.

| Variable | Function |
|---|---|
| `DRYADS_S3_PUBLIC_ENDPOINT` | Optional. By default the browser retrieves images, video and rasters through the address of the application itself, and no setting is required. Where this variable is set, the browser is instead directed to the object storage at the given address, which must then be reachable from every browser in use. |
| `DRYADS_API_TOKEN` | Optional access token. Where it is not set, the application is accessible to any party that can reach the host. |
| `DRYADS_DEM_PATH` | Path of the elevation raster (Section 5.8) |
| `DRYADS_LANDCOVER_PATH` | Path of the land-cover raster (Section 5.8) |
| `DRYADS_BASEMAP_URL` | Optional address of a map tile service used as the map background. Where it is set, the operator's browser retrieves map tiles from that service. |

Raster files are placed in the directory `data/` of the repository and are
referred to by paths beginning with `/data/`.

# 10. Fault resolution

| Observation | Cause and remedy |
|---|---|
| No model is offered for selection | The directory `models/` is empty or the model was not registered. The Models page states the reason. |
| A model is registered but returns no detections, or misplaced boxes | The manifest does not correspond to the model. The fields `input` and `output.decoder` are to be verified against the specification in Sections 3 and 4. |
| Results are listed but images, video or downloads do not load | `DRYADS_S3_PUBLIC_ENDPOINT` is set to an address that the browser cannot reach. The variable is to be removed from the file `.env` and the application restarted. |
| The status indicator reads *offline* | A service is not running. Consult `docker compose ps` and `docker compose logs api`. |
| An execution remains at the start and does not progress | The processing service is not running or is occupied. Consult `docker compose logs worker-cpu`. Four executions are processed concurrently; a monitoring session occupies one of them for its duration. |
| An execution is marked *running* without activity | The execution was interrupted by a restart. It is to be deleted on the Jobs page and started again. |
| Monitoring reports that the stream cannot be opened | The address is not reachable from the application host. |
| A recorded clip cannot be played in the browser | The clip was recorded by an earlier version of the application in a format not supported by browsers. It can be downloaded and played in a desktop media player. |
| The ignition location is not accepted | The location lies outside the raster coverage. |
| The Simulate page reports that no rasters are configured | `DRYADS_DEM_PATH` or `DRYADS_LANDCOVER_PATH` refers to a file that does not exist. |
| A simulation is rejected for insufficient coverage | More than half of the simulated area lies outside the raster files (Section 5.8). |

# Annex A. Model manifests

The content of the manifests under which the four models are registered is
reproduced below. Comments are omitted.

## A.1 Fire and smoke detection

```yaml
id: fire-smoke-yolov4
name: Fire and smoke detection (YOLOv4)
version: 1.0.0
description: Detects smoke plumes and open flame in RGB imagery. Darknet YOLOv4 export.
task: detect
modality: image

runtime:
  format: onnx
  file: model.onnx
  providers: [CUDAExecutionProvider, CPUExecutionProvider]

input:
  width: 416
  height: 416
  layout: NCHW
  color: RGB
  letterbox: false
  pad_value: 114
  scale: 0.003921568627451
  mean: [0.0, 0.0, 0.0]
  std:  [1.0, 1.0, 1.0]

output:
  decoder: yolo_v4
  layout: "1,n,1,4"
  nms: {iou: 0.45, conf: 0.25, class_agnostic: false, max_det: 300}

classes:
  0: smoke
  1: fire

metrics:
  dataset: dryads-fire-smoke-v1
  samples: 19979
  map50: null
  map50_95: null

citation: null
authors: [SCAN Lab, NKUA]
```

## A.2 Waste detection, close range

```yaml
id: waste-close
name: Waste detection (close range)
version: 1.0.0
description: Detects waste in RGB imagery taken at close range. Four classes.
task: detect
modality: image

runtime:
  format: onnx
  file: waste-close.onnx
  providers: [CUDAExecutionProvider, CPUExecutionProvider]

input:
  width: 640
  height: 640
  layout: NCHW
  color: RGB
  letterbox: true
  pad_value: 114
  scale: 0.003921568627451
  mean: [0.0, 0.0, 0.0]
  std:  [1.0, 1.0, 1.0]

output:
  decoder: yolo_v8
  layout: "1,4+nc,8400"
  nms: {iou: 0.45, conf: 0.25, class_agnostic: false, max_det: 300}

classes:
  0: plastic
  1: glass
  2: paper
  3: wood

citation: null
authors: []
```

## A.3 Waste detection, long range

The manifest is identical to that of Annex A.2, with the following
differences:

```yaml
id: waste-far
name: Waste detection (long range)
description: Detects waste in RGB imagery taken from a distance. Single class.

runtime:
  file: waste-far.onnx

classes:
  0: waste
```

## A.4 Fire evolution

```yaml
id: fire-evolution-hybrid
name: Fire evolution (hybrid physics + transformer)
version: 1.0.0
description: >
  Hybrid wildfire evolution: a 20 m level-set physics simulator coupled with a
  100 m spatio-temporal transformer predicting burn increments, fused and
  restarted per cycle.
task: simulate
modality: geospatial

runtime:
  format: torch_pickle
  file: best.pt
  providers: [CPUExecutionProvider]

simulation:
  kind: hybrid_increment_transformer
  sidecars: [run_metadata.json, preprocess_spec.json]
  grid:
    area_m: 3000
    fine_cell_m: 20
    coarse_cell_m: 100
  time:
    physics_dt_min: 5
    history_offsets_min: [30, 60]
    horizons_min: [60, 120]
  mask_threshold: 0.4

metrics:
  primary_metric: inc_iou
  inc_iou: 0.2707
  stage: stage_b

citation: null
authors: [SCAN Lab, NKUA]
```

# Annex B. Export formats of detection results

| Format | Content |
|---|---|
| COCO | One JSON file in the COCO format, with the sections `images`, `annotations` and `categories`. Boxes are given as x, y, width and height in pixels; each annotation carries its confidence in the field `score`. |
| YOLO | One ZIP archive containing `classes.txt` and one label file per image or video frame. Each line of a label file holds the class number and the box centre, width and height, normalised to the image size. |
| CSV | One row per detection: identifier, frame number, file name, class number, class name, confidence, the box corners x1, y1, x2, y2 in pixels, and time. |
| GeoJSON | One GeoJSON FeatureCollection with one feature per detection. The box and all attributes are held in the properties of the feature. |
