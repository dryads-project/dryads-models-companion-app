# Simulation input data

The fire evolution simulation needs two static rasters and per-request weather.
Nothing is fetched from the network at runtime — weather is part of the
`POST /api/simulations` request, and rasters are local files configured via
`DRYADS_DEM_PATH` and `DRYADS_LANDCOVER_PATH`.

## Shipped demo data

`data/demo/dem.tif` and `data/demo/landcover.tif` are **synthetic** (generated
by `dryads make-demo-data`): rolling hills and an SCL-style landcover field
around 38.00 N, 23.70 E, ~110 m resolution, EPSG:4326. They exist so a
simulation runs within a minute of install; they are not real terrain.

## Real data sources

- **DEM**: [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/data-collections/copernicus-contributing-missions/copernicus-dem)
  (30 m, global). Any single-band elevation GeoTIFF in metres works; the
  sampler reprojects from the raster's CRS automatically.
- **Landcover**: the model was trained on **Sentinel-2 Scene Classification
  (SCL)** class codes (4 vegetation, 5 not-vegetated, 6 water, …). Supply a
  raster carrying SCL codes for your area, or remap another product
  (e.g. [CORINE Land Cover](https://land.copernicus.eu/en/products/corine-land-cover))
  to the SCL codes the model expects — vegetation-like classes → 4,
  bare/artificial → 5, water bodies → 6.

Both rasters should cover the 3 × 3 km square around any ignition point you
intend to simulate, so keep a 1.5 km margin around your area of interest.
Cells the rasters do not cover (or that hold nodata) are filled with the
median of the covered ones; if more than half of the square is missing in
either raster, the simulation fails with a coverage error. The full
requirements — formats, coordinate systems, resolution, the demo files'
extent — are in Sections 6.3 and 6.4 of the [user guide](user-guide.md).

## Weather

`POST /api/simulations` takes either one weather entry (constant conditions)
or a series of `{hour, temp_c, humidity_pct, wind_speed_kmh, wind_dir_deg}`
points, linearly interpolated over the simulation (wind direction circularly).
