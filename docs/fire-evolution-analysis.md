# Fire evolution model — analysis (M6)

Analysis of the delivered `fire-evolution-model/hybrid model/` folder, per
PROJECT_BRIEF.md §5. Every claim below carries file/line evidence from the delivered
code. **No code was executed**; the checkpoint was inspected only by listing
its zip structure and statically disassembling its pickle (no unpickling).

**Headline: this is not a single neural network. It is a hybrid system** — a
20 m level-set *physics* simulator coupled with a 100 m encoder–decoder
*transformer*, run in an interleaved fuse-and-restart loop. The `.pt` file is
only the transformer's weights; the physics model is pure Python/NumPy/SciPy
with no learned parameters.

---

## 1. What is in `best.pt`

A plain PyTorch **`state_dict`** (an `OrderedDict` of tensors) — not a
ScriptModule, not a pickled `nn.Module`.

- Zip inspection: 179 entries, 173 tensor blobs, a single `best/data.pkl`
  whose static disassembly references only `collections.OrderedDict`,
  `torch.FloatStorage`, and `torch._utils._rebuild_tensor_v2` — i.e. pure
  tensors, no code objects. Keys are `spatial.*`, `temporal.*`, `decoder.*`.
- Loading therefore **requires the architecture classes from the delivered
  code**: `FireSpatioTemporalModel` assembled from `run_metadata.json` by
  `inference.py:425-448` (`build_model_from_run_metadata`), then
  `inference.py:65-84` (`load_checkpoint_strict`) does
  `model.load_state_dict(..., strict=True)` after stripping any `module.`
  prefix. It also tolerates a `{"state_dict": ...}` wrapper
  (`inference.py:72-73`).
- Architecture (`fire_model.py:40-119`): `SpatialEncoder` (conv stem +
  local-attention blocks, 30×30 → 15×15 tokens, embed 96) →
  `TemporalTokenEncoder` (d_out 128, 3 layers, spatial mixer) →
  `FireTransformerDecoder` (2 layers, causal, max_steps 8). All
  hyperparameters come from `run_metadata.json` `"model"`; ~10 MB of fp32
  weights.

## 2. Exact transformer input tensors

Four tensors, built in `inference.py:356-419`
(`build_inference_tensors_from_backend_csv`), all `float32`:

| Tensor | Shape | Meaning |
|---|---|---|
| `x_enc` | `[1, T_hist, 14, 30, 30]` | history frames (channels below) |
| `rel_times_enc` | `[1, T_hist, 1]` | hours *before* the anchor (last history frame), `inference.py:390-391` |
| `x_dec_in` | `[1, 2, 6, 30, 30]` | future weather frames (fire slot zeroed, filled during rollout) |
| `rel_times_dec` | `[1, 2, 1]` | hours *after* the anchor, `inference.py:411-412` |
| `lengths` | `[1]` | valid history length (`inference.py:671`) |

`T_hist ≥ 2` is enforced (`inference.py:167-169`); the operational pipeline
uses exactly 2 history frames at ignition+30 and +60 minutes
(`main.py:64-66`, `HISTORY_STEPS_MIN = [30, 60]`).

**Encoder channel order** (`run_metadata.json` → `data.encoder_feature_names`,
assembled in exactly that order by `inference.py:275-294`):

| idx | name | content |
|---|---|---|
| 0–6 | `lc_2, lc_4, lc_5, lc_6, lc_7, lc_8, lc_10` | one-hot **Sentinel-2 SCL** landcover classes (2 dark, 4 vegetation, 5 not-vegetated, 6 water, 7/8 cloud, 10 cirrus — source: SCL_20m asset, `landcover_grid.py:615-696`, NDVI-cross-checked by `landcover_adjustment.py`) |
| 7 | `elevation_z` | z-scored elevation (Copernicus DEM via STAC, `landcover_grid.py:564` area) |
| 8–10 | `temp_z, humidity_z, windspeed_z` | z-scored weather |
| 11–12 | `winddir_sin, winddir_cos` | wind direction as sin/cos of degrees (`inference.py:213-217`) |
| 13 | `fire_merged` | binary burned mask, `(fire > 0)` (`inference.py:264-265`); **`encoder_fire_channel_idx = 13`** |

**Decoder raw channels** (6, `data.decoder_feature_names`): `temp_z,
humidity_z, windspeed_z, winddir_sin, winddir_cos, fire_merged` — the fire
slot (**index 5**, `decoder_fire_slot`) is a placeholder zeroed at build time
(`inference.py:318-319`) and overwritten during rollout with the previous
accumulated fire state. The model itself consumes **8** decoder channels
(`C_dec_model = 8`): the rollout appends a **frontier** channel (ring around
the previous increment, radius 1) and a **previous-increment "candidate"**
channel (weighted unburned rings, radius 3, weights 1.0/0.5/0.25)
(`run_metadata.json` `data.*`, `tile_training/rollout.py:104-118` docstring,
`tile_training/masks.py:268`).

## 3. Normalisation — constants and where they live

`preprocess_spec.json` → `continuous_stats`: per-variable `clip_lo`,
`clip_hi`, `mean`, `std` for `Elevation`, `temp`, `humidity`, `windspeed`.
Applied by `inference.py:200-210` (`normalize_grid`): replace non-finite with
mean → clip to `[clip_lo, clip_hi]` → `(x − mean)/std`. Wind direction is not
z-scored: degrees → sin/cos (`inference.py:213-217`). Landcover one-hots and
the fire mask are 0/1. These constants are training-set statistics — they
ship with the model and must never be recomputed per deployment.

## 4. Output tensor and semantics

`forward` returns `logits_new` `[B, T_out=2, 30, 30]` (`fire_model.py:246-254`).
These are **logits of the burn *increment*** — newly burned area per future
step, not the total burned mask and not arrival time. Evidence: metric names
`inc_iou`/`newGT`/`newPR` (`best_checkpoint_info.json`, `test_best.txt`), and
the export path `inference.py:758-766`:

- `pred_increment_prob = sigmoid(logits_new)`
- `pred_accum_prob` = increment accumulated onto the previous state with
  `accum_mode = "max"` (`_accumulated_probs_with_feedback_override`,
  `inference.py:503-569`)
- binary masks thresholded at **`eval_mask_threshold = 0.4`**
  (`run_metadata.json` `loss.eval_mask_threshold`)
- exported per horizon as `pred_h{minutes}.csv` with columns
  `pred_increment_prob/bin`, `pred_accum_prob/bin`, and aliases
  `pred_fire_merged_prob`, `pred_fire_merged` (`inference.py:459-500`).

## 5. Single-step or sequence?

**One forward pass emits both future steps (`T_out = 2`), with autoregressive
feedback handled *inside* the rollout helper**, not by naive re-invocation:
`rollout_autoregressive_increment` (`tile_training/rollout.py:64`, called with
`rollout_mode="free_run"`, `teacher_forcing_ratio=0.0` at
`inference.py:718-752`) runs the decoder step by step, writing the previous
accumulated state into the decoder fire slot and rebuilding
frontier/candidate channels between steps. Do **not** call `model.forward`
per step yourself; use the delivered rollout function — that is the semantics
the checkpoint was trained under (`eval_rollout_mode: "free_run"`).

Longer horizons are achieved at the *system* level by the fuse-and-restart
loop (see §8), not by extending `T_out` (the checkpoint is trained for
`T_out = 2`; the decoder's `max_steps` is 8 but weights were selected on
2-step free-run metrics).

## 6. Spatial grid

Two nested grids over a fixed **3 km × 3 km** AOI centred on the ignition
point (`main.py:50-59`):

- **Fine physics grid: 20 m cells → 150×150** (`FINE_CELL_SIZE_M = 20`)
- **Coarse transformer grid: 100 m cells → 30×30** (`COARSE_CELL_SIZE_M = 100`)

Cells are laid out in **EPSG:3857** metres around the centre, then each cell
centre is converted back to EPSG:4326 lat/lon
(`landcover_grid.py:313-369`, `_build_base_cells`). Data flows as a long-form
table (`datetime, r, c, latitude, longitude, …`), not a raster: one row per
cell per timestamp, 900 rows per coarse frame (`inference.py:148-155`).
Fine→coarse fire aggregation is *component-area preserving*
(`grid_resolution.py:130-209`), not naive block-OR.

## 7. Time step

- **Physics**: 5-minute steps, 180-minute default run (`main.py:62-63`).
- **Transformer**: relative times are in **hours** (`inference.py:390, 411`);
  operationally the two decoder steps are **+60 and +120 minutes** after the
  anchor (`main.py:67`, `PRED_HORIZONS_MIN = [60, 120]`), i.e. ≈1 h per
  decoder step. Horizons are not hard-coded in the model — they enter via
  `rel_times_dec` — but the checkpoint was trained on this cadence.

## 8. System composition (the part the spec's hypothesis missed)

`run_full_pipeline.py` orchestrates (`_make_final_fused_timeline`,
`run_full_pipeline.py:648-760`):

1. **Physics run** from the ignition mask: level-set solver on the 20 m grid —
   continuous front field `phi` advected with Godunov gradients under CFL
   sub-stepping (`fire_spread_model.py:769-880`). Rate of spread =
   wind-magnitude base × directional head/flank/back factors × fuel from SCL
   class (vegetation 1.0, not-vegetated 0.5, water 0.0, else 0.25) × slope ×
   temperature × humidity factors (`compute_fire_speed`,
   `fire_spread_model.py:802-843`). No learned parameters.
2. **ML input CSV**: history frames at +30/+60 min aggregated to the coarse
   grid, plus future weather frames (`main.py`, `fire_spread_model_predict.py`).
3. **Transformer pass 1** → increment/accumulated masks at +60/+120 min
   horizons.
4. **Fusion** at the first horizon: physics mask ∪ transformer mask projected
   to the fine grid (`_fuse_overlap_frame`, `_project_fused_coarse_to_fine`).
5. **Physics restart** from the fused frame to the second horizon
   (`_rerun_physics_from_fused_frame`, `run_full_pipeline.py:580`).
6. **Transformer pass 2** with the fused first-horizon mask injected as
   decoder feedback for step 2 (`feedback_acc_override`,
   `run_full_pipeline.py:632-645`, consumed at `inference.py:620-752`).
7. **Final fused timeline** of fine-grid frames with `frame_role` metadata.

## 9. Static vs user inputs (and a deployment constraint)

| Input | Source in the delivered pipeline | Nature |
|---|---|---|
| Ignition point(s) + timestamp | hard-coded `IGNITION_POINTS` (`main.py:36-46`) | **user input** |
| Landcover (SCL) + NDVI cross-check | Sentinel-2 via Copernicus Dataspace STAC (`landcover_grid.py:22-23`), S3 creds from `.env` | static per AOI, **fetched at runtime** |
| Elevation | Copernicus DEM via STAC | static per AOI, **fetched at runtime** |
| Weather (temp, RH, wind speed/dir) | **Open-Meteo API**, hourly archive + forecast (`landcover_grid.py:119-247`) | dynamic, **fetched at runtime** |
| Fire state | physics output / transformer feedback | state |

⚠️ The delivered pipeline performs **runtime network egress** (Copernicus
STAC, Open-Meteo) — incompatible as-is with the stack's air-gap requirement
(PROJECT_BRIEF.md §1). For M7 the acquisition layer must be replaced: static rasters
(DEM, landcover) from `data/demo/` or user-supplied files, and weather from
user input, per the spec's own `POST /api/simulations` contract. The model
code itself (physics + transformer + rollout) has no network dependency.
Note: `requirements.txt` pins the geo pipeline but **omits torch** — the
delivered environment assumes torch is provided separately.

## 10. Deviations from the spec's working hypothesis (§5)

The hypothesis ("multi-channel raster stack → next-step fire mask, applied
autoregressively for N steps") is contradicted on several points; per the
spec, the examples win:

1. **Two models, not one** — a physics level-set CA at 20 m plus a
   transformer at 100 m, fused and restarted (§8 above).
2. **Encoder–decoder over a time sequence**, not a single-step image-to-image
   map: ≥2 history frames with relative times, plus *future weather* as
   decoder inputs.
3. Output is **increment probability**, not next total mask; accumulation is
   an explicit post-step (`max`), threshold 0.4.
4. Fixed **T_out = 2** horizons per invocation; longer runs come from the
   fuse-and-restart loop, not free-running the network N times.
5. Landcover is **Sentinel-2 SCL one-hots** (7 classes), not a fuel-model
   categorical layer; slope is *not* an input channel (elevation is; the
   physics model derives slope internally, `fire_spread_model.py:797-799`).
6. Data is a **long-form cell table** (900 rows/frame CSV), not a raster
   stack; grid geometry is generated in EPSG:3857 around the ignition.

## 11. Traced minimal code path (operational inference)

```
main.run_pipeline()                                 main.py
  CopernicusDynamicGrid → cells + landcover/DEM/weather   landcover_grid.py:313
  HybridFireSpreadModel physics 0→180 min @ 5 min          fire_spread_model.py
  aggregate 20 m → 100 m frames                            grid_resolution.py:212
  → ml_inference_input.csv  (2 history + 2 future frames)

inference.run_inference_from_csv(csv, out, model_dir)      inference.py:620
  validate_inference_csv          inference.py:117   (900 rows/frame, ≥2 hist)
  build_inference_tensors_...     inference.py:356   (channels §2, z-scores §3)
  build_model_from_run_metadata   inference.py:425   (arch from run_metadata.json)
  load_checkpoint_strict          inference.py:65    (state_dict, strict=True)
  rollout_autoregressive_increment tile_training/rollout.py:64  (free_run)
  sigmoid → increment probs; accumulate (max, thr 0.4)     inference.py:758
  export pred_h{60,120}.csv       inference.py:459

run_full_pipeline._make_final_fused_timeline               run_full_pipeline.py:648
  fuse (physics ∪ transformer), restart physics, second pass with
  feedback_acc_override, final fused fine-grid timeline
```

## 12. Implications for the `simulation:` manifest block (for M7 review)

Grounded in the above, the block should describe — **proposed, pending your
review, not yet implemented**:

```yaml
simulation:
  kind: hybrid_increment_transformer     # not the spec's hypothesised shape
  weights: best.pt                       # state_dict; arch from run_metadata.json
  sidecars: [run_metadata.json, preprocess_spec.json]   # authoritative; never inline their contents
  grid:
    area_m: 3000
    fine_cell_m: 20        # physics level-set
    coarse_cell_m: 100     # transformer 30x30
    layout_crs: EPSG:3857  # cells generated around ignition, centres reported in EPSG:4326
  time:
    physics_dt_min: 5
    history_offsets_min: [30, 60]
    horizons_min: [60, 120]              # per fuse-and-restart cycle
  inputs:
    user: [ignition_points, weather_series]   # weather per §5: user input, no Open-Meteo egress
    static: [landcover_scl, elevation]        # from local rasters (data/demo or user-supplied)
  output:
    increment_prob + accumulated_prob per horizon, mask_threshold: 0.4
```

Review decisions (M6 review, 2026-07-27):

1. **Weather is user-supplied, never fetched live** (reviewer decision). The
   Open-Meteo path is not carried into the stack; `POST /api/simulations`
   takes the weather conditions in the request. Static rasters (DEM,
   landcover) come from local files, defaulting to `data/demo/`.
2. Vendoring vs re-implementation: the delivered inference/physics modules
   are vendored verbatim into the backend (the §5 rule — model files on disk
   win — argues against rewriting them); the stack adds only the thin
   orchestration and data-assembly layer around them.
3. Torch: none pinned in the delivery; the stack pins CPU torch ≥2.x and
   verifies `load_state_dict(strict=True)` against the delivered checkpoint.
