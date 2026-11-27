import numpy as np
import pytest

from dryads.registry.manifest import InputSpec
from dryads.runners.vision.preprocess import boxes_to_original, preprocess


def spec(**overrides: object) -> InputSpec:
    base: dict[str, object] = {"width": 640, "height": 640}
    base.update(overrides)
    return InputSpec.model_validate(base)


def gray(width: int, height: int, value: int = 128) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


class TestLetterbox:
    def test_geometry(self) -> None:
        tensor, params = preprocess(gray(200, 100), spec())
        assert tensor.shape == (1, 3, 640, 640)
        assert tensor.dtype == np.float32
        assert params.gain_x == pytest.approx(3.2)
        assert params.gain_y == pytest.approx(3.2)
        assert params.pad_x == 0.0
        assert params.pad_y == 160.0

    def test_padding_value(self) -> None:
        tensor, _ = preprocess(gray(200, 100), spec(pad_value=114))
        # Top rows are padding: 114 scaled by 1/255.
        assert tensor[0, 0, 0, 0] == pytest.approx(114 / 255)
        # Centre is image content: 128 scaled by 1/255.
        assert tensor[0, 0, 320, 320] == pytest.approx(128 / 255)

    def test_boxes_round_trip(self) -> None:
        _, params = preprocess(gray(200, 100), spec())
        model_space = np.asarray([[0, 160, 640, 480, 0.9, 0]], dtype=np.float32)
        original = boxes_to_original(model_space, params)
        np.testing.assert_allclose(original[0, :4], [0, 0, 200, 100], atol=1e-4)

    def test_clipping(self) -> None:
        _, params = preprocess(gray(200, 100), spec())
        outside = np.asarray([[-50, 0, 10000, 700, 0.9, 0]], dtype=np.float32)
        clipped = boxes_to_original(outside, params)
        assert clipped[0, 0] == 0.0
        assert clipped[0, 2] == 200.0
        assert clipped[0, 3] == 100.0


class TestPlainResize:
    def test_anisotropic_gains(self) -> None:
        _, params = preprocess(gray(320, 160), spec(letterbox=False))
        assert params.gain_x == pytest.approx(2.0)
        assert params.gain_y == pytest.approx(4.0)
        model_space = np.asarray([[64, 64, 128, 128, 0.9, 0]], dtype=np.float32)
        original = boxes_to_original(model_space, params)
        np.testing.assert_allclose(original[0, :4], [32, 16, 64, 32], atol=1e-4)


class TestChannels:
    def test_rgb_conversion(self) -> None:
        image = np.zeros((640, 640, 3), dtype=np.uint8)
        image[:, :, 0] = 255  # blue in BGR
        tensor, _ = preprocess(image, spec(color="RGB", letterbox=False))
        assert tensor[0, 2, 0, 0] == pytest.approx(1.0)  # ends up in the R..G..B slot 2
        assert tensor[0, 0, 0, 0] == pytest.approx(0.0)

    def test_bgr_passthrough(self) -> None:
        image = np.zeros((640, 640, 3), dtype=np.uint8)
        image[:, :, 0] = 255
        tensor, _ = preprocess(image, spec(color="BGR", letterbox=False))
        assert tensor[0, 0, 0, 0] == pytest.approx(1.0)

    def test_nhwc_layout(self) -> None:
        tensor, _ = preprocess(gray(640, 640), spec(layout="NHWC"))
        assert tensor.shape == (1, 640, 640, 3)

    def test_mean_std(self) -> None:
        image = np.full((640, 640, 3), 255, dtype=np.uint8)
        tensor, _ = preprocess(
            image, spec(letterbox=False, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        )
        assert tensor[0, 0, 0, 0] == pytest.approx((1.0 - 0.5) / 0.5)
