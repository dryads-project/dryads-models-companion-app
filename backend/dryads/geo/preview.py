"""Terrain preview rendering: hillshaded DEM tinted by SCL landcover -> PNG.

Gives the air-gapped map something real to show without any tile server.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

# SCL class -> RGB. Muted, legible under the survey-paper UI.
_SCL_COLORS: dict[int, tuple[int, int, int]] = {
    2: (120, 120, 115),  # dark area
    4: (110, 150, 105),  # vegetation
    5: (200, 185, 140),  # not vegetated
    6: (125, 160, 195),  # water
    7: (205, 200, 190),  # unclassified
    8: (210, 205, 195),  # cloud
    10: (215, 210, 200),  # cirrus
}
_FALLBACK_RGB = (180, 175, 160)


def _warp_to_grid(
    path: Path,
    bounds: tuple[float, float, float, float],
    size: int,
    resampling: Resampling,
) -> NDArray[np.float32]:
    west, south, east, north = bounds
    destination = np.full((size, size), np.nan, dtype=np.float32)
    with rasterio.open(path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            dst_transform=from_bounds(west, south, east, north, size, size),
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return destination


def _hillshade(
    dem: NDArray[np.float32],
    bounds: tuple[float, float, float, float],
    azimuth_deg: float = 315.0,
    altitude_deg: float = 45.0,
) -> NDArray[np.float32]:
    west, south, east, north = bounds
    size = dem.shape[0]
    mid_lat = math.radians((south + north) / 2)
    cell_x_m = (east - west) * 111_320 * math.cos(mid_lat) / size
    cell_y_m = (north - south) * 111_320 / size
    filled = np.nan_to_num(dem, nan=float(np.nanmedian(dem)))
    dy, dx = np.gradient(filled, cell_y_m, cell_x_m)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    azimuth = math.radians(azimuth_deg)
    altitude = math.radians(altitude_deg)
    shaded = np.sin(altitude) * np.cos(slope) + np.cos(altitude) * np.sin(slope) * np.cos(
        azimuth - aspect
    )
    return np.asarray(np.clip(shaded, 0.0, 1.0), dtype=np.float32)


def render_preview_png(
    dem_path: Path,
    landcover_path: Path,
    bounds: tuple[float, float, float, float],
    size: int = 512,
) -> bytes:
    dem = _warp_to_grid(dem_path, bounds, size, Resampling.bilinear)
    landcover = _warp_to_grid(landcover_path, bounds, size, Resampling.nearest)

    rgb = np.full((size, size, 3), _FALLBACK_RGB, dtype=np.float32)
    codes = np.nan_to_num(landcover, nan=-1).round().astype(np.int32)
    for code, color in _SCL_COLORS.items():
        rgb[codes == code] = color

    shade = _hillshade(dem, bounds)
    shaded = rgb * (0.55 + 0.45 * shade)[..., None]
    image = np.clip(shaded, 0, 255).astype(np.uint8)

    ok, buffer = cv2.imencode(".png", image[:, :, ::-1])  # RGB -> BGR for cv2
    if not ok:
        raise ValueError("failed to encode terrain preview")
    return bytes(buffer.tobytes())
