"""The escape hatch: load a decoder from a Python file inside the model directory.

A manifest with ``output.decoder: custom`` must ship a file (``output.decoder_file``,
default ``decoder.py``) exposing::

    def decode(outputs, spec, num_classes, input_size): ...

with the same contract as the built-in decoders (see dryads.decoders.base).
Note this executes code from the model directory — only install model plugins
you trust, exactly as you would a Python package.
"""

import importlib.util
from pathlib import Path
from typing import cast

from dryads.decoders.base import DecodeFn, DecoderError
from dryads.registry.manifest import OutputSpec


def load_custom_decoder(model_dir: Path, spec: OutputSpec) -> DecodeFn:
    path = model_dir / spec.decoder_file
    if not path.is_file():
        raise DecoderError(
            f"custom decoder file '{spec.decoder_file}' not found in {model_dir}"
        )
    module_spec = importlib.util.spec_from_file_location(
        f"dryads_custom_decoder_{model_dir.name.replace('-', '_')}", path
    )
    if module_spec is None or module_spec.loader is None:
        raise DecoderError(f"cannot load custom decoder from {path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    fn = getattr(module, "decode", None)
    if not callable(fn):
        raise DecoderError(f"{path} does not define a callable decode()")
    return cast(DecodeFn, fn)
