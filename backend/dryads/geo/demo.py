"""Synthetic demo rasters so a simulation runs out of the box (§5).

Deterministic, clearly-synthetic terrain: rolling hills DEM and a Sentinel-2
SCL-style landcover grid (mostly vegetation, bare patches, one lake). Real
deployments should replace these with Copernicus DEM and a real landcover
raster — see docs/simulation-data.md.
"""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

DEMO_CENTER_LAT = 38.0
DEMO_CENTER_LON = 23.7
DEMO_SIZE = 220  # cells per side
DEMO_RES_DEG = 0.001  # ~111 m N-S

SCL_VEGETATION = 4
SCL_NOT_VEGETATED = 5
SCL_WATER = 6


def _grids(size: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:size, 0:size]
    return x / size, y / size


def demo_dem(size: int = DEMO_SIZE) -> np.ndarray:
    x, y = _grids(size)
    hills = (
        420
        + 180 * np.sin(2 * np.pi * (1.3 * x + 0.2))
        + 140 * np.cos(2 * np.pi * (1.7 * y + 0.6))
        + 90 * np.sin(2 * np.pi * (2.9 * x + 1.9 * y))
    )
    ridge = 260 * np.exp(-(((x - 0.65) * 3.2) ** 2))
    return np.asarray(np.clip(hills + ridge, 20, None), dtype=np.float32)


def demo_landcover(size: int = DEMO_SIZE) -> np.ndarray:
    x, y = _grids(size)
    lc = np.full((size, size), SCL_VEGETATION, dtype=np.uint8)
    bare = (np.sin(2 * np.pi * (2.1 * x + 0.4)) * np.cos(2 * np.pi * (1.4 * y))) > 0.62
    lc[bare] = SCL_NOT_VEGETATED
    lake = ((x - 0.30) ** 2 + (y - 0.68) ** 2) < 0.004
    lc[lake] = SCL_WATER
    return lc


def write_demo_rasters(
    directory: Path,
    center_lat: float = DEMO_CENTER_LAT,
    center_lon: float = DEMO_CENTER_LON,
    size: int = DEMO_SIZE,
    res_deg: float = DEMO_RES_DEG,
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    west = center_lon - size * res_deg / 2
    north = center_lat + size * res_deg / 2
    transform = from_origin(west, north, res_deg, res_deg)
    profile = {
        "driver": "GTiff",
        "width": size,
        "height": size,
        "count": 1,
        "crs": "EPSG:4326",
        "transform": transform,
        "compress": "deflate",
    }

    dem_path = directory / "dem.tif"
    with rasterio.open(dem_path, "w", dtype="float32", nodata=-9999.0, **profile) as dst:
        dst.write(demo_dem(size), 1)
        dst.update_tags(source="synthetic demo terrain, not real data")

    landcover_path = directory / "landcover.tif"
    with rasterio.open(landcover_path, "w", dtype="uint8", nodata=0, **profile) as dst:
        dst.write(demo_landcover(size), 1)
        dst.update_tags(
            source="synthetic demo landcover (Sentinel-2 SCL class codes), not real data"
        )

    return dem_path, landcover_path
