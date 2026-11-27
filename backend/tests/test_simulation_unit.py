import numpy as np
import pytest
from rasterio.transform import from_origin

from dryads.geo.demo import write_demo_rasters
from dryads.geo.vectorize import mask_to_polygons_wgs84
from dryads.models.schemas import SimulationCreate, WeatherPoint
from dryads.registry import Manifest
from dryads.runners.simulation.hybrid import (
    CycleFrame,
    build_fine_grid,
    ignition_mask,
    sample_raster,
    weather_at,
)
from dryads.tasks.simulation import _select_output_frames
from tests.conftest import make_manifest_dict


def wp(**overrides: float) -> WeatherPoint:
    base = {"hour": 0, "temp_c": 30, "humidity_pct": 40, "wind_speed_kmh": 20, "wind_dir_deg": 0}
    base.update(overrides)
    return WeatherPoint.model_validate(base)


class TestFineGrid:
    def test_geometry(self) -> None:
        grid = build_fine_grid(38.0, 23.7, area_m=3000, cell_m=20)
        assert grid.size == 150
        # The 4-cell block around the centre must bracket the requested centre.
        centre_idx = 75 * 150 + 75
        assert grid.lats[centre_idx] == pytest.approx(38.0, abs=0.001)
        assert grid.lons[centre_idx] == pytest.approx(23.7, abs=0.001)
        # Neighbouring cells are 20 m apart in the metric CRS.
        import pyproj

        to_m = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
        x0, y0 = to_m.transform(grid.lons[0], grid.lats[0])
        x1, y1 = to_m.transform(grid.lons[1], grid.lats[1])
        assert np.hypot(x1 - x0, y1 - y0) == pytest.approx(20.0, abs=0.1)


class TestWeather:
    def test_constant(self) -> None:
        assert weather_at([wp(temp_c=31)], hour=5.0)["temp"] == 31

    def test_interpolation(self) -> None:
        series = [wp(hour=0, temp_c=20), wp(hour=2, temp_c=30)]
        assert weather_at(series, 1.0)["temp"] == pytest.approx(25)
        assert weather_at(series, 5.0)["temp"] == 30  # clamped at the end

    def test_wind_direction_is_circular(self) -> None:
        series = [wp(hour=0, wind_dir_deg=350), wp(hour=2, wind_dir_deg=10)]
        assert weather_at(series, 1.0)["winddir"] == pytest.approx(0.0, abs=1e-6)

    def test_request_requires_sorted_hours(self) -> None:
        with pytest.raises(ValueError, match="increasing"):
            SimulationCreate.model_validate(
                {
                    "model_id": "m",
                    "ignition": {"type": "Point", "coordinates": [23.7, 38.0]},
                    "weather": [wp(hour=2).model_dump(), wp(hour=1).model_dump()],
                }
            )


class TestIgnition:
    def test_point_marks_one_cell(self) -> None:
        grid = build_fine_grid(38.0, 23.7, 3000, 20)
        mask = ignition_mask(grid, {"type": "Point", "coordinates": [23.7, 38.0]})
        assert int(mask.sum()) == 1

    def test_polygon_marks_cells(self) -> None:
        grid = build_fine_grid(38.0, 23.7, 3000, 20)
        d = 0.001  # ~100 m box around the centre
        polygon = {
            "type": "Polygon",
            "coordinates": [
                [
                    [23.7 - d, 38.0 - d],
                    [23.7 + d, 38.0 - d],
                    [23.7 + d, 38.0 + d],
                    [23.7 - d, 38.0 + d],
                    [23.7 - d, 38.0 - d],
                ]
            ],
        }
        mask = ignition_mask(grid, polygon)
        assert int(mask.sum()) >= 25


class TestVectorize:
    def test_square_mask_roundtrip(self) -> None:
        import pyproj

        to_m = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
        x0, y0 = to_m.transform(23.7, 38.0)
        transform = from_origin(x0, y0, 20, 20)
        mask = np.zeros((50, 50), dtype=bool)
        mask[10:20, 10:20] = True

        geometry = mask_to_polygons_wgs84(mask, transform, simplify_m=5)
        assert geometry is not None
        lon, lat = geometry.centroid.x, geometry.centroid.y
        assert lon == pytest.approx(23.7, abs=0.02)
        assert lat == pytest.approx(38.0, abs=0.02)

    def test_empty_mask(self) -> None:
        transform = from_origin(0, 0, 20, 20)
        assert mask_to_polygons_wgs84(np.zeros((10, 10), dtype=bool), transform) is None


class TestSampleRaster:
    def test_demo_rasters_sample(self, tmp_path) -> None:
        dem, landcover = write_demo_rasters(tmp_path)
        grid = build_fine_grid(38.0, 23.7, 3000, 20)
        elevation = sample_raster(dem, grid.lons[:100], grid.lats[:100])
        assert np.isfinite(elevation).all()
        assert (elevation > 0).all()
        classes = sample_raster(landcover, grid.lons[:100], grid.lats[:100])
        assert set(np.unique(np.round(classes))) <= {2, 4, 5, 6, 7, 8, 10}


class TestSimulationManifest:
    def test_valid_block(self) -> None:
        data = make_manifest_dict(
            id="sim",
            task="simulate",
            runtime={"format": "torch_pickle", "file": "best.pt"},
            simulation={"kind": "hybrid_increment_transformer"},
        )
        del data["input"], data["output"], data["classes"]
        manifest = Manifest.model_validate(data)
        assert manifest.simulation is not None
        assert manifest.simulation.time.horizons_min == [60, 120]

    def test_unknown_kind_rejected(self) -> None:
        data = make_manifest_dict(id="sim", task="simulate", simulation={"kind": "magic"})
        del data["input"], data["output"], data["classes"]
        with pytest.raises(ValueError, match="kind"):
            Manifest.model_validate(data)

    def test_misaligned_offsets_rejected(self) -> None:
        data = make_manifest_dict(
            id="sim",
            task="simulate",
            simulation={
                "kind": "hybrid_increment_transformer",
                "time": {
                    "physics_dt_min": 5,
                    "history_offsets_min": [30, 61],
                    "horizons_min": [60],
                },
            },
        )
        del data["input"], data["output"], data["classes"]
        with pytest.raises(ValueError, match="align"):
            Manifest.model_validate(data)


class TestOutputSelection:
    def test_cadence_and_final_frame(self) -> None:
        frames = [
            CycleFrame(minutes=m, role="physics", mask=np.zeros((2, 2), dtype=bool))
            for m in range(0, 185, 5)
        ]
        selected = _select_output_frames(frames, timestep_minutes=60)
        assert [f.minutes for f in selected] == [60, 120, 180]

    def test_last_frame_always_included(self) -> None:
        frames = [
            CycleFrame(minutes=m, role="physics", mask=np.zeros((2, 2), dtype=bool))
            for m in (0, 30, 50)
        ]
        selected = _select_output_frames(frames, timestep_minutes=60)
        assert [f.minutes for f in selected] == [50]
