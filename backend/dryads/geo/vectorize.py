"""Raster mask -> simplified WGS84 polygons (isochrone vectorisation, §5)."""

from typing import Any

import numpy as np
import pyproj
import rasterio.features
from numpy.typing import NDArray
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform
from shapely.ops import unary_union

_TO_WGS84 = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)


def mask_to_polygons_wgs84(
    mask: NDArray[np.bool_],
    transform: Any,  # affine.Affine in the mask's CRS (EPSG:3857)
    simplify_m: float = 10.0,
) -> BaseGeometry | None:
    """Vectorise a boolean mask to a (Multi)Polygon in EPSG:4326.

    Simplification happens in the metric CRS, where the tolerance means metres.
    Returns None for an empty mask.
    """
    data = np.ascontiguousarray(mask.astype(np.uint8))
    if not data.any():
        return None
    polygons = [
        shape(geometry)
        for geometry, value in rasterio.features.shapes(data, mask=data > 0, transform=transform)
        if value == 1
    ]
    if not polygons:
        return None
    merged = unary_union(polygons)
    if simplify_m > 0:
        merged = merged.simplify(simplify_m, preserve_topology=True)
    return shapely_transform(_TO_WGS84.transform, merged)


def geometry_to_wkt(geometry: BaseGeometry) -> str:
    return str(geometry.wkt)


def geometry_to_geojson(geometry: BaseGeometry) -> dict[str, Any]:
    return dict(mapping(geometry))
