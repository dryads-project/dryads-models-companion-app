import json
from importlib.metadata import version as pkg_version
from pathlib import Path

import typer
import uvicorn

app = typer.Typer(
    name="dryads", help="Dryads Companion App command line interface.", no_args_is_help=True
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@app.command()
def version() -> None:
    """Print the installed dryads package version."""
    typer.echo(pkg_version("dryads"))


@app.command()
def infer(
    model: str = typer.Option(..., "--model", help="Model id from the registry"),
    input_path: Path = typer.Option(
        ..., "--input", exists=True, help="Image file or directory of images"
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit one JSON object per file"),
) -> None:
    """Run a registered detection model on an image (or directory) and print detections."""
    # Imported here so `dryads version` etc. stay fast and dependency-light.
    from dryads.registry import get_registry
    from dryads.runners.vision.infer import VisionRunner

    registry = get_registry()
    registered = registry.get(model)
    if registered is None:
        known = ", ".join(sorted(m.manifest.id for m in registry.models())) or "<none>"
        typer.echo(
            f"error: model '{model}' not found in {registry.models_dir} (registered: {known})",
            err=True,
        )
        raise typer.Exit(code=1)

    if input_path.is_dir():
        paths = sorted(
            p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not paths:
            typer.echo(f"error: no images found in {input_path}", err=True)
            raise typer.Exit(code=1)
    else:
        paths = [input_path]

    runner = VisionRunner(registered)
    for path in paths:
        detections = runner.infer_path(path)
        if as_json:
            typer.echo(
                json.dumps({"file": str(path), "detections": [d.to_dict() for d in detections]})
            )
            continue
        typer.echo(f"{path}: {len(detections)} detection(s)")
        for d in detections:
            typer.echo(
                f"  {d.class_name:<16} {d.confidence:.3f}  "
                f"[{d.x1:.1f}, {d.y1:.1f}, {d.x2:.1f}, {d.y2:.1f}]"
            )


@app.command()
def api(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Run the API server."""
    uvicorn.run("dryads.api.app:app", host=host, port=port)


@app.command("make-demo-data")
def make_demo_data(
    output: Path = typer.Option(Path("data/demo"), "--output", help="Target directory"),
) -> None:
    """Regenerate the synthetic demo DEM and landcover rasters."""
    from dryads.geo.demo import write_demo_rasters

    dem, landcover = write_demo_rasters(output)
    typer.echo(f"wrote {dem}")
    typer.echo(f"wrote {landcover}")


if __name__ == "__main__":
    app()
