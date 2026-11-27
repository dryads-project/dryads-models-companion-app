"""GeoTIFF/COG output for simulation step masks."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def write_mask_cog(
    path: Path, mask: NDArray[np.bool_], transform: Any, crs: str = "EPSG:3857"
) -> None:
    """Write a boolean mask as a single-band Cloud-Optimized GeoTIFF.

    Falls back to a plain tiled GeoTIFF if this GDAL build lacks the COG driver.
    """
    data = mask.astype(np.uint8)
    base: dict[str, Any] = {
        "dtype": "uint8",
        "count": 1,
        "height": data.shape[0],
        "width": data.shape[1],
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "nodata": 0,
    }
    try:
        with rasterio.open(path, "w", driver="COG", **base) as dst:
            dst.write(data, 1)
    except Exception:
        logger.warning("COG driver unavailable; writing plain GeoTIFF for %s", path.name)
        with rasterio.open(path, "w", driver="GTiff", tiled=True, **base) as dst:
            dst.write(data, 1)
