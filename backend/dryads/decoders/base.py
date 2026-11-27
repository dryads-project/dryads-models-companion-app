"""Decoder contract.

A decoder turns raw ONNX session outputs into an ``[n, 6]`` float32 array of
``x1, y1, x2, y2, confidence, class_id`` in **model-input pixel space** (the
vision runner maps boxes back to source-image coordinates afterwards). NMS per
the manifest's ``output.nms`` block happens inside the decoder.
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dryads.registry.manifest import OutputSpec

# (outputs, output spec, number of classes, model input size (width, height))
DecodeFn = Callable[
    [Sequence[NDArray[Any]], OutputSpec, int, tuple[int, int]],
    NDArray[np.float32],
]

EMPTY_DETECTIONS: NDArray[np.float32] = np.empty((0, 6), dtype=np.float32)


class DecoderError(Exception):
    """Raised when model output does not match what the decoder expects."""


def resolve_dim(token: str, num_classes: int) -> int | None:
    """Resolve one layout token: an integer, 'nc', 'n' (wildcard), or a '+' sum."""
    token = token.strip()
    if token == "n":
        return None
    total = 0
    for part in token.split("+"):
        part = part.strip()
        if part == "nc":
            total += num_classes
        elif part.isdigit():
            total += int(part)
        else:
            raise DecoderError(f"unparseable dimension '{token}' in layout")
    return total


def assert_layout(shape: Sequence[int], layout: str, num_classes: int) -> None:
    """Assert an output tensor shape against a manifest layout string like '1,4+nc,8400'."""
    expected = [resolve_dim(token, num_classes) for token in layout.split(",")]
    ok = len(shape) == len(expected) and all(
        want is None or got == want for got, want in zip(shape, expected, strict=True)
    )
    if not ok:
        rendered = ",".join("n" if e is None else str(e) for e in expected)
        raise DecoderError(
            f"output shape {tuple(shape)} does not match manifest layout "
            f"'{layout}' (expected {rendered} with nc={num_classes})"
        )
