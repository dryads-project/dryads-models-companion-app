"""Download URL shapes. Presigning is local computation; no storage is contacted."""

from dryads.storage import ObjectStorage


def make(public_endpoint: str | None) -> ObjectStorage:
    return ObjectStorage(
        endpoint="http://minio:9000",
        public_endpoint=public_endpoint,
        access_key="k",
        secret_key="s",
        bucket="dryads",
    )


def test_default_urls_are_same_origin_paths() -> None:
    url = make(None).presigned_get("jobs/abc/frames/000000.jpg")
    # A path, so the browser asks whatever address it reached the app on.
    assert url.startswith("/storage/dryads/jobs/abc/frames/000000.jpg?")
    assert "X-Amz-Signature=" in url
    assert "minio" not in url


def test_public_endpoint_gives_direct_urls() -> None:
    url = make("https://files.example.org").presigned_get("jobs/abc/clip.mp4")
    assert url.startswith("https://files.example.org/dryads/jobs/abc/clip.mp4?")
