from pathlib import Path

import numpy as np
import pytest

from dryads.decoders import DECODERS, DecoderError, resolve_decoder
from dryads.decoders.base import assert_layout
from dryads.registry.manifest import NMSSpec, OutputSpec

SIZE = (640, 640)


def spec_for(decoder: str, layout: str | None = None, **nms: float | bool | int) -> OutputSpec:
    return OutputSpec(decoder=decoder, layout=layout, nms=NMSSpec(**nms))  # type: ignore[arg-type]


class TestLayoutAssert:
    def test_matches(self) -> None:
        assert_layout((1, 6, 8400), "1,4+nc,8400", num_classes=2)

    def test_wildcard(self) -> None:
        assert_layout((1, 12345, 1, 4), "1,n,1,4", num_classes=80)

    def test_mismatch_raises_with_detail(self) -> None:
        with pytest.raises(DecoderError, match="1,4\\+nc,8400"):
            assert_layout((1, 7, 8400), "1,4+nc,8400", num_classes=2)

    def test_garbage_token(self) -> None:
        with pytest.raises(DecoderError, match="unparseable"):
            assert_layout((1,), "banana", num_classes=2)


class TestYoloV8:
    def make_pred(self) -> np.ndarray:
        pred = np.zeros((1, 6, 8400), dtype=np.float32)
        pred[0, :, 10] = [100, 200, 40, 60, 0.9, 0.1]  # A: class 0
        pred[0, :, 500] = [102, 202, 40, 60, 0.8, 0.05]  # B: duplicate of A, lower conf
        pred[0, :, 999] = [400, 400, 100, 100, 0.2, 0.7]  # C: class 1
        return pred

    def test_decode_known_boxes(self) -> None:
        result = DECODERS["yolo_v8"](
            [self.make_pred()], spec_for("yolo_v8", "1,4+nc,8400"), 2, SIZE
        )
        assert result.shape == (2, 6)
        a, c = result[0], result[1]
        np.testing.assert_allclose(a, [80, 170, 120, 230, 0.9, 0], atol=1e-5)
        np.testing.assert_allclose(c, [350, 350, 450, 450, 0.7, 1], atol=1e-5)

    def test_conf_threshold_filters_everything(self) -> None:
        result = DECODERS["yolo_v8"]([self.make_pred()], spec_for("yolo_v8", conf=0.95), 2, SIZE)
        assert result.shape == (0, 6)

    def test_layout_mismatch(self) -> None:
        with pytest.raises(DecoderError, match="does not match"):
            spec = spec_for("yolo_v8", "1,4+nc,8400")
            DECODERS["yolo_v8"]([np.zeros((1, 6, 100), dtype=np.float32)], spec, 2, SIZE)

    def test_wrong_class_count(self) -> None:
        with pytest.raises(DecoderError, match="4\\+nc"):
            pred = np.zeros((1, 6, 8400), dtype=np.float32)
            DECODERS["yolo_v8"]([pred], spec_for("yolo_v8"), 5, SIZE)


class TestYoloV5:
    def test_objectness_is_folded_in(self) -> None:
        pred = np.zeros((1, 10, 7), dtype=np.float32)
        pred[0, 0] = [100, 200, 40, 60, 0.5, 1.0, 0.0]  # obj 0.5 * cls 1.0 = conf 0.5
        result = DECODERS["yolo_v5"]([pred], spec_for("yolo_v5", "1,n,5+nc", conf=0.25), 2, SIZE)
        assert result.shape == (1, 6)
        np.testing.assert_allclose(result[0], [80, 170, 120, 230, 0.5, 0], atol=1e-5)

    def test_below_threshold_after_objectness(self) -> None:
        pred = np.zeros((1, 10, 7), dtype=np.float32)
        pred[0, 0] = [100, 200, 40, 60, 0.3, 0.6, 0.0]  # 0.3 * 0.6 = 0.18 < 0.25
        result = DECODERS["yolo_v5"]([pred], spec_for("yolo_v5", conf=0.25), 2, SIZE)
        assert result.shape == (0, 6)


class TestYoloV4:
    def make_outputs(self) -> list[np.ndarray]:
        boxes = np.zeros((1, 4, 1, 4), dtype=np.float32)
        confs = np.zeros((1, 4, 2), dtype=np.float32)
        boxes[0, 0, 0] = [0.1, 0.2, 0.3, 0.4]
        confs[0, 0] = [0.9, 0.1]
        boxes[0, 1, 0] = [0.11, 0.21, 0.31, 0.41]  # near-duplicate of anchor 0
        confs[0, 1] = [0.8, 0.05]
        boxes[0, 2, 0] = [0.6, 0.6, 0.8, 0.8]
        confs[0, 2] = [0.1, 0.7]
        return [boxes, confs]

    def test_decode_scales_normalized_boxes(self) -> None:
        result = DECODERS["yolo_v4"](
            self.make_outputs(), spec_for("yolo_v4", "1,n,1,4"), 2, SIZE
        )
        assert result.shape == (2, 6)
        np.testing.assert_allclose(result[0], [64, 128, 192, 256, 0.9, 0], atol=1e-4)
        np.testing.assert_allclose(result[1], [384, 384, 512, 512, 0.7, 1], atol=1e-4)

    def test_requires_two_outputs(self) -> None:
        with pytest.raises(DecoderError, match="two output tensors"):
            DECODERS["yolo_v4"]([self.make_outputs()[0]], spec_for("yolo_v4"), 2, SIZE)

    def test_anchor_count_mismatch(self) -> None:
        boxes, confs = self.make_outputs()
        with pytest.raises(DecoderError, match="disagree"):
            DECODERS["yolo_v4"]([boxes[:, :3], confs], spec_for("yolo_v4"), 2, SIZE)


class TestRawBoxes:
    def test_passthrough_with_conf_floor(self) -> None:
        pred = np.asarray(
            [[[10, 10, 50, 50, 0.9, 0], [60, 60, 90, 90, 0.1, 1], [5, 5, 20, 20, 0.5, 1]]],
            dtype=np.float32,
        )
        result = DECODERS["raw_boxes"]([pred], spec_for("raw_boxes", conf=0.25), 2, SIZE)
        assert result.shape == (2, 6)
        assert result[0, 4] == pytest.approx(0.9)
        assert result[1, 4] == pytest.approx(0.5)


class TestResolve:
    def test_unknown_decoder(self) -> None:
        with pytest.raises(DecoderError, match="unknown decoder"):
            resolve_decoder(spec_for("yolo_v99"), Path("/nonexistent"))

    def test_custom_decoder_loaded_from_model_dir(self, tmp_path: Path) -> None:
        (tmp_path / "decoder.py").write_text(
            "import numpy as np\n"
            "def decode(outputs, spec, num_classes, input_size):\n"
            "    return np.asarray([[1, 2, 3, 4, 0.5, 0]], dtype=np.float32)\n"
        )
        fn = resolve_decoder(spec_for("custom"), tmp_path)
        result = fn([], spec_for("custom"), 2, SIZE)
        assert result.shape == (1, 6)

    def test_custom_decoder_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(DecoderError, match="decoder.py"):
            resolve_decoder(spec_for("custom"), tmp_path)
