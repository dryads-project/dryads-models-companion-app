# The model manifest (`model.yaml`)

A model is a directory dropped into the `models/` volume. The directory must
contain a manifest named exactly `model.yaml` and the weights file it names —
nothing else is required. For a step-by-step walkthrough, including how to read
a model's input and output shapes from the ONNX file, see section 2 of the
[user guide](user-guide.md). The registry scans `models/`, validates every manifest, and refuses
invalid ones with a precise reason (shown on the app's **Models** page, in the
API via `POST /api/models/reload`, and in the logs). The registry hot-reloads: adding,
removing, or editing a model directory takes effect without a restart.

```
models/
└── fire-smoke-yolov9s/
    ├── model.yaml
    └── model.onnx
```

## Full example (detection)

```yaml
id: fire-smoke-yolov9s          # unique slug (lowercase letters, digits, dashes), immutable
name: Fire and smoke detection
version: 1.0.0
description: Detects smoke plumes and open flame in RGB imagery.
task: detect                    # detect | segment | simulate
modality: image                 # image | geospatial

runtime:
  format: onnx                  # onnx | torchscript | torch_pickle
  file: model.onnx              # relative to the model directory
  providers:                    # tried in order, first available wins; CPU fallback is automatic
    - TensorrtExecutionProvider
    - CUDAExecutionProvider
    - CPUExecutionProvider

input:
  width: 640
  height: 640
  layout: NCHW                  # NCHW | NHWC
  color: RGB                    # RGB | BGR
  letterbox: true               # aspect-preserving resize with padding; false = plain resize
  pad_value: 114
  scale: 0.003921568627451      # multiply pixels by this (1/255) before mean/std
  mean: [0.0, 0.0, 0.0]
  std:  [1.0, 1.0, 1.0]

output:
  decoder: yolo_v8              # see "Decoders" below
  layout: "1,4+nc,8400"         # optional; the decoder asserts the tensor against it
  nms:
    iou: 0.45
    conf: 0.25
    class_agnostic: false
    max_det: 300

classes:
  0: smoke
  1: fire

metrics:                        # free-form, rendered on the model card
  dataset: dryads-fire-smoke-v1
  samples: 19979

citation: null                  # DOI once minted
authors: [SCAN Lab, NKUA]
```

Unknown fields are rejected — a typo fails loudly instead of being silently
ignored.

## Decoders

`output.decoder` names how raw model output becomes detections. All decoders
produce boxes in model-input pixels; the runner maps them back to source-image
coordinates.

| Name | Expected output | Notes |
|---|---|---|
| `yolo_v8` | `[1, 4+nc, anchors]`, xywh, no objectness | YOLOv8/v9 exports; the Dryads models use this |
| `yolo_v5` | `[1, anchors, 5+nc]`, xywh + objectness | YOLOv5/v7 exports; confidence = objectness × class score |
| `yolo_v4` | two tensors: boxes `[1, n, 1, 4]` (xyxy, normalized 0–1) + confidences `[1, n, nc]` | Darknet→ONNX converter convention |
| `raw_boxes` | `[n, 6]` or `[1, n, 6]`: `x1, y1, x2, y2, conf, class_id` | already decoded and NMS'd; only the confidence floor and `max_det` apply |
| `custom` | anything | loads `decode()` from a Python file in the model directory |

`output.layout` is documentation that bites: when present, the decoder asserts
the actual tensor shape against it. Tokens are integers, `nc` (number of
classes), `n` (wildcard), and `+` sums — e.g. `"1,4+nc,8400"` or `"1,n,1,4"`.

### Custom decoders

Set `decoder: custom` and ship a Python file (default `decoder.py`, override
with `output.decoder_file`) exposing:

```python
def decode(outputs, spec, num_classes, input_size):
    """outputs: list of numpy arrays from the ONNX session
    spec: the manifest's output block (spec.nms.iou etc.)
    num_classes: len(classes)
    input_size: (width, height) of the model input
    returns: float32 array [n, 6] = x1, y1, x2, y2, confidence, class_id
             in model-input pixels
    """
```

A custom decoder is code you are choosing to run — treat third-party model
directories with the same trust you'd give a Python package.

## Simulation models

For `task: simulate`, the `input`, `output`, and `classes` blocks are replaced
by a `simulation:` block. Its schema is derived from the delivered fire
evolution model (see [fire-evolution-analysis.md](fire-evolution-analysis.md)):

```yaml
runtime:
  format: torch_pickle
  file: best.pt                 # a state_dict for the transformer

simulation:
  kind: hybrid_increment_transformer    # the only supported kind
  sidecars: [run_metadata.json, preprocess_spec.json]   # must sit next to the weights
  grid:
    area_m: 3000                # side of the simulated square around the ignition
    fine_cell_m: 20             # physics grid
    coarse_cell_m: 100          # transformer grid; must divide the fine grid exactly
  time:
    physics_dt_min: 5
    history_offsets_min: [30, 60]
    horizons_min: [60, 120]
  mask_threshold: 0.4
```

Everything under `simulation:` except `kind` is optional and defaults to the
values shown, which are the ones the delivered model was trained with.

## Validation rules worth knowing

- `id` must match `^[a-z0-9][a-z0-9-]*$` and be unique across the registry;
  duplicates are refused (first one wins).
- `task: detect` and `segment` require `input`, `output`, and `classes`;
  `task: simulate` requires `simulation` and forbids the other three.
- `runtime.file` must exist in the model directory or registration is refused.
  The registry rescans when any file in a model directory changes, so a model
  refused because its weights were still copying registers once they land.
- `std` must not contain zeros; `nms.iou`/`nms.conf` must be within 0–1.
