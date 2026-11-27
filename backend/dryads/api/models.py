from typing import Any

from fastapi import APIRouter, HTTPException

from dryads.registry import get_registry

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("")
async def list_models() -> list[dict[str, Any]]:
    """Parsed manifests of every registered model."""
    return [m.manifest.model_dump(mode="json") for m in get_registry().models()]


@router.post("/reload")
async def reload_models() -> dict[str, Any]:
    """Force a full registry rescan; reports what was refused and why."""
    registry = get_registry()
    registry.scan()
    return {
        "models": [m.manifest.id for m in registry.models()],
        "errors": [{"directory": e.directory, "reason": e.reason} for e in registry.errors()],
    }


@router.get("/{model_id}")
async def get_model(model_id: str) -> dict[str, Any]:
    """Model card: the full manifest of one registered model."""
    model = get_registry().get(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"model '{model_id}' is not registered")
    return model.manifest.model_dump(mode="json")
