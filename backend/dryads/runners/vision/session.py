"""ONNX Runtime session construction with execution-provider resolution."""

import logging

import onnxruntime as ort

from dryads.registry.loader import RegisteredModel

logger = logging.getLogger(__name__)

FALLBACK_PROVIDER = "CPUExecutionProvider"


class SessionError(Exception):
    """Raised when an inference session cannot be built for a model."""


def select_provider(requested: list[str], available: list[str]) -> str:
    """First requested provider that is available; CPU fallback otherwise."""
    for provider in requested:
        if provider in available:
            return provider
    return FALLBACK_PROVIDER


def build_session(model: RegisteredModel) -> ort.InferenceSession:
    manifest = model.manifest
    if manifest.runtime.format != "onnx":
        raise SessionError(
            f"model '{manifest.id}' has runtime.format '{manifest.runtime.format}'; "
            "the vision runner only executes ONNX models"
        )
    available = list(ort.get_available_providers())
    selected = select_provider(manifest.runtime.providers, available)
    if selected not in manifest.runtime.providers:
        logger.warning(
            "model %s: none of the requested providers %s are available (available: %s); "
            "falling back to %s",
            manifest.id,
            manifest.runtime.providers,
            available,
            FALLBACK_PROVIDER,
        )
    # Loud on purpose: silently landing on CPU when you expected TensorRT is the
    # classic way to lose an order of magnitude of throughput.
    logger.info("model %s: using execution provider %s", manifest.id, selected)
    return ort.InferenceSession(str(model.weights_path), providers=[selected])
