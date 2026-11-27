"""Named output decoders. A manifest's ``output.decoder`` selects one of these
by name, or ``custom`` to load ``decode()`` from a file in the model directory.
"""

from pathlib import Path

from dryads.decoders import raw_boxes, yolo_v4, yolo_v5, yolo_v8
from dryads.decoders.base import DecodeFn, DecoderError, assert_layout
from dryads.decoders.custom import load_custom_decoder
from dryads.registry.manifest import OutputSpec

DECODERS: dict[str, DecodeFn] = {
    "yolo_v8": yolo_v8.decode,
    "yolo_v5": yolo_v5.decode,
    "yolo_v4": yolo_v4.decode,
    "raw_boxes": raw_boxes.decode,
}


def resolve_decoder(spec: OutputSpec, model_dir: Path) -> DecodeFn:
    if spec.decoder == "custom":
        return load_custom_decoder(model_dir, spec)
    try:
        return DECODERS[spec.decoder]
    except KeyError:
        known = ", ".join(sorted([*DECODERS, "custom"]))
        raise DecoderError(f"unknown decoder '{spec.decoder}' (known: {known})") from None


__all__ = [
    "DECODERS",
    "DecodeFn",
    "DecoderError",
    "assert_layout",
    "resolve_decoder",
]
