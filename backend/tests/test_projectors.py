"""Projector acceptance tests (§3.3, M4).

Expected lon/lat values are hand-computed constants, not re-derived from the
implementation: on the equator one metre north is 1/6378137 rad of latitude,
i.e. degrees(1/6378137) = 8.983152841e-6 degrees, and the same per metre east.
"""

import math

import pytest

from dryads.geo import (
    HomographyProjector,
    NullProjector,
    PinholeProjector,
    ProjectorConfigError,
    bottom_centre,
    build_projector,
    parse_projector_config,
)

DEG_PER_METRE_AT_EQUATOR = 8.983152841e-6
TOL_DEG = 1e-9  # ~0.1 mm


def make_pinhole(**overrides: object) -> PinholeProjector:
    values: dict[str, object] = {
        "fx": 1000.0,
        "fy": 1000.0,
        "cx": 320.0,
        "cy": 240.0,
        "lat": 0.0,
        "lon": 0.0,
        "alt": 100.0,
        "yaw": 0.0,
        "pitch": -90.0,
        "roll": 0.0,
    }
    values.update(overrides)
    return PinholeProjector(**values)  # type: ignore[arg-type]


class TestPinhole:
    def test_nadir_principal_point_lands_at_platform(self) -> None:
        result = make_pinhole().project(320, 240)
        assert result is not None
        lon, lat = result
        assert lon == pytest.approx(0.0, abs=TOL_DEG)
        assert lat == pytest.approx(0.0, abs=TOL_DEG)

    def test_nadir_pixel_offset_maps_east(self) -> None:
        # 100 px right of centre at fx=1000 -> tan = 0.1 -> 10 m east at 100 m AGL.
        result = make_pinhole().project(420, 240)
        assert result is not None
        lon, lat = result
        assert lon == pytest.approx(10 * DEG_PER_METRE_AT_EQUATOR, abs=TOL_DEG)
        assert lat == pytest.approx(0.0, abs=TOL_DEG)

    def test_nadir_pixel_below_centre_maps_south(self) -> None:
        # Heading north, looking straight down: image up is north, so +y (down
        # in the image) walks south. 240 px at fy=1000 -> 24 m south.
        result = make_pinhole().project(320, 480)
        assert result is not None
        lon, lat = result
        assert lat == pytest.approx(-24 * DEG_PER_METRE_AT_EQUATOR, abs=TOL_DEG)
        assert lon == pytest.approx(0.0, abs=TOL_DEG)

    def test_oblique_45_east_heading(self) -> None:
        # Heading east, 45 degrees down: centre ray meets ground 100 m east.
        result = make_pinhole(yaw=90.0, pitch=-45.0).project(320, 240)
        assert result is not None
        lon, lat = result
        assert lon == pytest.approx(100 * DEG_PER_METRE_AT_EQUATOR, abs=1e-8)
        assert lat == pytest.approx(0.0, abs=1e-8)

    def test_horizon_returns_none(self) -> None:
        level = make_pinhole(pitch=0.0)
        assert level.project(320, 240) is None  # dead level
        assert level.project(320, 100) is None  # above the horizon

    def test_latitude_scales_longitude(self) -> None:
        # At 60N, one metre east spans 1/cos(60) = 2x the equatorial longitude.
        result = make_pinhole(lat=60.0).project(420, 240)
        assert result is not None
        lon, _ = result
        expected = 10 * DEG_PER_METRE_AT_EQUATOR / math.cos(math.radians(60))
        assert lon == pytest.approx(expected, rel=1e-6)

    def test_dem_hill_intersects_short_of_flat_ground(self) -> None:
        class Plateau:
            """Flat 0 m terrain except a 50 m plateau east of 5 m east."""

            def elevation(self, lon: float, lat: float) -> float | None:
                return 50.0 if lon > 5 * DEG_PER_METRE_AT_EQUATOR else 0.0

        # 45 degrees down looking east from 100 m: flat ground -> 100 m east;
        # with the plateau the ray meets terrain at 50 m height -> 50 m east.
        projector = make_pinhole(yaw=90.0, pitch=-45.0, dem=Plateau())
        result = projector.project(320, 240)
        assert result is not None
        lon, _ = result
        assert lon == pytest.approx(50 * DEG_PER_METRE_AT_EQUATOR, rel=1e-3)


class TestHomography:
    # Linear mapping: lon = 23.7 + px * 1e-5, lat = 38.0 - py * 1e-5.
    POINTS = [
        (0.0, 0.0, 23.7, 38.0),
        (640.0, 0.0, 23.7064, 38.0),
        (640.0, 480.0, 23.7064, 37.9952),
        (0.0, 480.0, 23.7, 37.9952),
    ]

    def test_corners_and_centre(self) -> None:
        projector = HomographyProjector(self.POINTS)
        for px, py, lon, lat in self.POINTS:
            result = projector.project(px, py)
            assert result is not None
            assert result[0] == pytest.approx(lon, abs=1e-9)
            assert result[1] == pytest.approx(lat, abs=1e-9)
        centre = projector.project(320, 240)
        assert centre is not None
        assert centre[0] == pytest.approx(23.7032, abs=1e-9)  # 23.7 + 320e-5
        assert centre[1] == pytest.approx(37.9976, abs=1e-9)  # 38.0 - 240e-5

    def test_too_few_points(self) -> None:
        with pytest.raises(ProjectorConfigError, match="4"):
            HomographyProjector(self.POINTS[:3])


class TestConfigAndHelpers:
    def test_null_default(self) -> None:
        assert isinstance(build_projector(None), NullProjector)
        assert NullProjector().project(1, 2) is None

    def test_bottom_centre(self) -> None:
        assert bottom_centre((10, 20, 30, 80)) == (20, 80)

    def test_parse_pinhole(self) -> None:
        config = parse_projector_config(
            {
                "type": "pinhole",
                "intrinsics": {"fx": 1000, "fy": 1000, "cx": 320, "cy": 240},
                "pose": {"lat": 0, "lon": 0, "alt": 100, "pitch": -90},
            }
        )
        assert config.type == "pinhole"

    def test_unknown_type_rejected(self) -> None:
        with pytest.raises(ProjectorConfigError, match="unknown projector type"):
            parse_projector_config({"type": "orthographic"})

    def test_invalid_fields_rejected(self) -> None:
        with pytest.raises(ProjectorConfigError, match="pinhole"):
            parse_projector_config({"type": "pinhole", "intrinsics": {}, "pose": {}})

    def test_end_to_end_from_config(self) -> None:
        projector = build_projector(
            {
                "type": "homography",
                "points": [
                    {"px": px, "py": py, "lon": lon, "lat": lat}
                    for px, py, lon, lat in TestHomography.POINTS
                ],
            }
        )
        result = projector.project(320, 240)
        assert result is not None
        assert result[0] == pytest.approx(23.7032, abs=1e-9)
