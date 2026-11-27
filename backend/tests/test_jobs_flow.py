"""M2 acceptance flow against a real Postgres/PostGIS + MinIO (started by `make test`):

upload an image via the API -> create a job -> execute the worker -> poll to
completed -> fetch features as GeoJSON -> export COCO/YOLO/CSV -> assets ->
delete cascades.
"""

import io
import tempfile
import uuid
import zipfile
from collections.abc import AsyncIterator
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from dryads.api.app import create_app
from dryads.tasks.detection import execute_detection_job


def png_bytes(width: int = 640, height: int = 640) -> bytes:
    ok, buffer = cv2.imencode(".png", np.full((height, width, 3), 90, dtype=np.uint8))
    assert ok
    return bytes(buffer.tobytes())


def mp4_bytes(frames: int = 30, fps: int = 10, size: int = 64) -> bytes:
    """A real (tiny) mp4 authored with PyAV."""
    import tempfile

    import av

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
        path = Path(handle.name)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = size
        stream.height = size
        stream.pix_fmt = "yuv420p"
        for i in range(frames):
            image = np.full((size, size, 3), (i * 7) % 255, dtype=np.uint8)
            video_frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    payload = path.read_bytes()
    path.unlink()
    return payload


@pytest.fixture
async def client(db_env: str, registry_env: Path) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def _run_job(client: httpx.AsyncClient, source_id: str, model_id: str = "toy-detect") -> str:
    created = await client.post("/api/jobs", json={"model_id": model_id, "source_id": source_id})
    assert created.status_code == 201, created.text
    job = created.json()
    assert job["status"] == "queued"
    await execute_detection_job(uuid.UUID(job["id"]))
    return str(job["id"])


async def _upload(client: httpx.AsyncClient, name: str, payload: bytes, mime: str) -> str:
    response = await client.post("/api/sources", files={"file": (name, payload, mime)})
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


class TestAcceptanceFlow:
    async def test_image_to_export(self, client: httpx.AsyncClient) -> None:
        source_id = await _upload(client, "scene.png", png_bytes(), "image/png")

        job_id = await _run_job(client, source_id)
        polled = (await client.get(f"/api/jobs/{job_id}")).json()
        assert polled["status"] == "completed", polled["error"]
        assert polled["progress"] == 1.0

        # Both detections stored: 0.9 smoke and the 0.12 fire (below manifest
        # conf, above the 0.05 job floor). Query-time filtering separates them.
        collection = (await client.get(f"/api/jobs/{job_id}/features")).json()
        assert collection["type"] == "FeatureCollection"
        assert len(collection["features"]) == 2
        feature = collection["features"][0]
        assert feature["geometry"] is None  # not georeferenced: normal, not an error
        assert feature["properties"]["class_name"] == "smoke"
        assert feature["properties"]["pixel_bbox"] == pytest.approx([270, 295, 370, 345], abs=0.5)

        filtered = (await client.get(f"/api/jobs/{job_id}/features?min_conf=0.5")).json()
        assert len(filtered["features"]) == 1
        by_class = (await client.get(f"/api/jobs/{job_id}/features?class_id=1")).json()
        assert len(by_class["features"]) == 1
        assert by_class["features"][0]["properties"]["confidence"] == pytest.approx(0.12, abs=1e-5)

        coco = (await client.get(f"/api/jobs/{job_id}/export?format=coco")).json()
        assert len(coco["images"]) == 1
        assert coco["images"][0]["width"] == 640
        assert len(coco["annotations"]) == 2
        assert [c["name"] for c in coco["categories"]] == ["smoke", "fire"]

        yolo = await client.get(f"/api/jobs/{job_id}/export?format=yolo")
        with zipfile.ZipFile(io.BytesIO(yolo.content)) as archive:
            assert "labels/scene.txt" in archive.namelist()

        csv_export = await client.get(f"/api/jobs/{job_id}/export?format=csv")
        assert len(csv_export.text.strip().splitlines()) == 3

        geojson = (await client.get(f"/api/jobs/{job_id}/export?format=geojson")).json()
        assert len(geojson["features"]) == 2

        assets = (await client.get(f"/api/jobs/{job_id}/assets")).json()
        assert {a["kind"] for a in assets} == {"frame", "annotated_image"}
        assert all(a["url"].startswith(("/storage/", "http")) for a in assets)
        assert all(a["frame_index"] == 0 for a in assets)

        deleted = await client.delete(f"/api/jobs/{job_id}")
        assert deleted.status_code == 204
        assert (await client.get(f"/api/jobs/{job_id}")).status_code == 404
        assert (await client.get(f"/api/jobs/{job_id}/features")).status_code == 404

    async def test_zip_of_images(self, client: httpx.AsyncClient) -> None:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("one.png", png_bytes())
            archive.writestr("two.png", png_bytes(1280, 720))
        source_id = await _upload(client, "batch.zip", buffer.getvalue(), "application/zip")

        job_id = await _run_job(client, source_id)
        job = (await client.get(f"/api/jobs/{job_id}")).json()
        assert job["status"] == "completed", job["error"]

        collection = (await client.get(f"/api/jobs/{job_id}/features")).json()
        frames = {f["properties"]["frame_index"] for f in collection["features"]}
        assert frames == {0, 1}
        by_frame = (await client.get(f"/api/jobs/{job_id}/features?frame=1")).json()
        assert {f["properties"]["attrs"]["file"] for f in by_frame["features"]} == {"two.png"}

        coco = (await client.get(f"/api/jobs/{job_id}/export?format=coco")).json()
        assert len(coco["images"]) == 2

    async def test_video_with_frame_stride(self, client: httpx.AsyncClient) -> None:
        source_id = await _upload(client, "clip.mp4", mp4_bytes(frames=30, fps=10), "video/mp4")
        created = await client.post(
            "/api/jobs",
            json={"model_id": "toy-detect", "source_id": source_id, "params": {"frame_stride": 10}},
        )
        assert created.status_code == 201
        job_id = created.json()["id"]
        await execute_detection_job(uuid.UUID(job_id))

        job = (await client.get(f"/api/jobs/{job_id}")).json()
        assert job["status"] == "completed", job["error"]

        # 30 frames, stride 10 -> frames 0, 10, 20 -> dense indices 0..2.
        collection = (await client.get(f"/api/jobs/{job_id}/features")).json()
        frames = sorted({f["properties"]["frame_index"] for f in collection["features"]})
        assert frames == [0, 1, 2]
        sample = collection["features"][-1]["properties"]
        assert sample["attrs"]["time_s"] == pytest.approx(2.0, abs=0.2)
        assert sample["t"] > collection["features"][0]["properties"]["t"]

        assets = (await client.get(f"/api/jobs/{job_id}/assets")).json()
        originals = [a for a in assets if a["kind"] == "frame"]
        overlays = [a for a in assets if a["kind"] == "annotated_image"]
        assert [a["frame_index"] for a in originals] == [0, 1, 2]
        assert len(overlays) == 3

        # One annotated video of the whole clip: every source frame, in a
        # format browsers play.
        videos = [a for a in assets if a["kind"] == "annotated_video"]
        assert len(videos) == 1
        assert videos[0]["content_type"] == "video/mp4"
        import av

        from dryads.storage import get_storage

        local = Path(tempfile.mkdtemp()) / "annotated.mp4"
        get_storage().download_to(videos[0]["s3_key"], local)
        with av.open(str(local)) as container:
            stream = container.streams.video[0]
            assert stream.codec_context.name == "h264"
            assert stream.codec_context.pix_fmt == "yuv420p"
            assert sum(1 for _ in container.decode(stream)) == 30

    async def test_images_produce_no_video(self, client: httpx.AsyncClient) -> None:
        source_id = await _upload(client, "still.png", png_bytes(), "image/png")
        job_id = await _run_job(client, source_id)
        assets = (await client.get(f"/api/jobs/{job_id}/assets")).json()
        assert not [a for a in assets if a["kind"] == "annotated_video"]


class TestGeoreferencedJob:
    # lon = 23.7 + px * 1e-5, lat = 38.0 - py * 1e-5 over the 640x640 toy image.
    PROJECTOR = {
        "type": "homography",
        "points": [
            {"px": 0, "py": 0, "lon": 23.7, "lat": 38.0},
            {"px": 640, "py": 0, "lon": 23.7064, "lat": 38.0},
            {"px": 640, "py": 640, "lon": 23.7064, "lat": 37.9936},
            {"px": 0, "py": 640, "lon": 23.7, "lat": 37.9936},
        ],
    }

    async def test_homography_populates_geometry(self, client: httpx.AsyncClient) -> None:
        source_id = await _upload(client, "scene.png", png_bytes(), "image/png")
        created = await client.post(
            "/api/jobs",
            json={
                "model_id": "toy-detect",
                "source_id": source_id,
                "params": {"projector": self.PROJECTOR},
            },
        )
        assert created.status_code == 201, created.text
        job_id = created.json()["id"]
        await execute_detection_job(uuid.UUID(job_id))
        job = (await client.get(f"/api/jobs/{job_id}")).json()
        assert job["status"] == "completed", job["error"]

        collection = (await client.get(f"/api/jobs/{job_id}/features")).json()
        smoke = next(f for f in collection["features"] if f["properties"]["class_name"] == "smoke")
        # Smoke bbox [270, 295, 370, 345] -> bottom-centre (320, 345)
        # -> lon 23.7 + 320e-5 = 23.7032, lat 38.0 - 345e-5 = 37.99655.
        assert smoke["geometry"]["type"] == "Point"
        lon, lat = smoke["geometry"]["coordinates"]
        assert lon == pytest.approx(23.7032, abs=1e-7)
        assert lat == pytest.approx(37.99655, abs=1e-7)
        assert smoke["properties"]["attrs"]["projector"]["type"] == "homography"

        # bbox filter hits only the smoke point (fire is at 23.701, 37.9988).
        inside = (
            await client.get(
                f"/api/jobs/{job_id}/features?bbox=23.7031,37.996,23.7033,37.997"
            )
        ).json()
        assert [f["properties"]["class_name"] for f in inside["features"]] == ["smoke"]
        elsewhere = (
            await client.get(f"/api/jobs/{job_id}/features?bbox=24.0,39.0,24.1,39.1")
        ).json()
        assert elsewhere["features"] == []

    async def test_invalid_projector_rejected_at_submit(self, client: httpx.AsyncClient) -> None:
        source_id = await _upload(client, "scene.png", png_bytes(64, 64), "image/png")
        response = await client.post(
            "/api/jobs",
            json={
                "model_id": "toy-detect",
                "source_id": source_id,
                "params": {"projector": {"type": "orthographic"}},
            },
        )
        assert response.status_code == 422
        assert "unknown projector type" in response.json()["detail"]


class TestJobFailures:
    async def test_stream_source_fails_cleanly(self, client: httpx.AsyncClient) -> None:
        response = await client.post(
            "/api/sources/stream", json={"url": "rtsp://camera.example/live"}
        )
        assert response.status_code == 201
        source_id = response.json()["id"]

        job_id = await _run_job(client, source_id)
        job = (await client.get(f"/api/jobs/{job_id}")).json()
        assert job["status"] == "failed"
        assert "Monitor runner" in job["error"]

    async def test_unregistered_model_rejected(self, client: httpx.AsyncClient) -> None:
        source_id = await _upload(client, "scene.png", png_bytes(64, 64), "image/png")
        response = await client.post(
            "/api/jobs", json={"model_id": "ghost", "source_id": source_id}
        )
        assert response.status_code == 400

    async def test_job_listing_filters(self, client: httpx.AsyncClient) -> None:
        listing = await client.get("/api/jobs?status=completed&model_id=toy-detect")
        assert listing.status_code == 200
        assert all(j["status"] == "completed" for j in listing.json())


class TestHardening:
    async def test_upload_filename_is_reduced_to_its_basename(
        self, client: httpx.AsyncClient
    ) -> None:
        response = await client.post(
            "/api/sources", files={"file": ("../../etc/evil.png", png_bytes(), "image/png")}
        )
        assert response.status_code == 201, response.text
        assert response.json()["filename"] == "evil.png"
        # ...and the job still runs end to end with it.
        job_id = await _run_job(client, str(response.json()["id"]))
        assert (await client.get(f"/api/jobs/{job_id}")).json()["status"] == "completed"

    async def test_export_honours_confidence_and_class_filters(
        self, client: httpx.AsyncClient
    ) -> None:
        source_id = await _upload(client, "a.png", png_bytes(), "image/png")
        job_id = await _run_job(client, source_id)

        everything = (await client.get(f"/api/jobs/{job_id}/export?format=coco")).json()
        assert len(everything["annotations"]) == 2  # 0.9 smoke + 0.12 fire (above the 0.05 floor)

        confident = (
            await client.get(f"/api/jobs/{job_id}/export?format=coco&min_conf=0.5")
        ).json()
        assert [a["category_id"] for a in confident["annotations"]] == [0]

        fire_only = (
            await client.get(f"/api/jobs/{job_id}/export?format=coco&class_id=1")
        ).json()
        assert [a["category_id"] for a in fire_only["annotations"]] == [1]


class TestJobListing:
    async def test_listing_says_what_each_job_is(self, client: httpx.AsyncClient) -> None:
        source_id = await _upload(client, "listed.png", png_bytes(), "image/png")
        job_id = await _run_job(client, source_id)
        stream = await client.post(
            "/api/sources/stream", json={"url": "rtsp://user:secret@camera.test:8554/live"}
        )
        stream_job = await client.post(
            "/api/jobs", json={"model_id": "toy-detect", "source_id": stream.json()["id"]}
        )

        listing = {j["id"]: j for j in (await client.get("/api/jobs")).json()}
        assert listing[job_id]["source_kind"] == "upload"
        assert listing[job_id]["source_name"] == "listed.png"
        assert listing[job_id]["simulation_id"] is None
        listed_stream = listing[stream_job.json()["id"]]
        assert listed_stream["source_kind"] == "stream"
        assert listed_stream["source_name"] == "rtsp://camera.test:8554/live"  # no credentials
