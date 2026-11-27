"""MinIO/S3 object storage wrapper.

Bucket layout: ``sources/{source_id}/…`` and ``jobs/{job_id}/…``. Downloads go
through presigned URLs — large files are never proxied through the API.

By default the URLs are same-origin paths under ``/storage/``, which the
frontend's nginx forwards to object storage. A browser can always reach those,
because it reached the app. With a public endpoint configured, the URLs point
straight at object storage on that address instead.
"""

import io
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlparse, urlsplit

from minio import Minio

from dryads.core.config import get_settings

_PART_SIZE = 10 * 1024 * 1024

# Path prefix the frontend proxy forwards to object storage (frontend/nginx.conf).
STORAGE_PROXY_PREFIX = "/storage"


def _client_for(endpoint: str, access_key: str, secret_key: str) -> Minio:
    parsed = urlparse(endpoint)
    if not parsed.netloc:
        raise ValueError(f"S3 endpoint must include a scheme, got '{endpoint}'")
    return Minio(
        parsed.netloc,
        access_key=access_key,
        secret_key=secret_key,
        secure=parsed.scheme == "https",
        # A fixed region skips the bucket-location lookup, which matters for the
        # public-endpoint client: it signs URLs for browsers and must not need
        # to reach that endpoint itself.
        region="us-east-1",
    )


class ObjectStorage:
    def __init__(
        self,
        endpoint: str,
        public_endpoint: str | None,
        access_key: str,
        secret_key: str,
        bucket: str,
    ) -> None:
        self.bucket = bucket
        self._client = _client_for(endpoint, access_key, secret_key)
        self._public_client = (
            _client_for(public_endpoint, access_key, secret_key) if public_endpoint else None
        )
        self._bucket_ensured = False

    def ensure_bucket(self) -> None:
        if not self._bucket_ensured:
            if not self._client.bucket_exists(self.bucket):
                self._client.make_bucket(self.bucket)
            self._bucket_ensured = True

    def put_stream(self, key: str, stream: BinaryIO, content_type: str | None = None) -> int:
        """Store a stream of unknown length; returns the stored size in bytes."""
        self.ensure_bucket()
        self._client.put_object(
            self.bucket,
            key,
            stream,
            length=-1,
            part_size=_PART_SIZE,
            content_type=content_type or "application/octet-stream",
        )
        return int(self._client.stat_object(self.bucket, key).size or 0)

    def put_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None:
        self.ensure_bucket()
        self._client.put_object(
            self.bucket,
            key,
            io.BytesIO(data),
            length=len(data),
            content_type=content_type or "application/octet-stream",
        )

    def put_file(self, key: str, path: Path, content_type: str | None = None) -> None:
        """Upload a local file (streamed from disk, any size)."""
        self.ensure_bucket()
        self._client.fput_object(
            self.bucket, key, str(path), content_type=content_type or "application/octet-stream"
        )

    def download_to(self, key: str, path: Path) -> None:
        self.ensure_bucket()
        self._client.fget_object(self.bucket, key, str(path))

    def presigned_get(self, key: str, expires: timedelta = timedelta(hours=1)) -> str:
        if self._public_client is not None:
            return str(self._public_client.presigned_get_object(self.bucket, key, expires=expires))
        # Same-origin mode: sign for the internal endpoint (the proxy forwards
        # with that Host header, so the signature stays valid) and hand the
        # browser only the path and query.
        signed = urlsplit(self._client.presigned_get_object(self.bucket, key, expires=expires))
        return f"{STORAGE_PROXY_PREFIX}{signed.path}?{signed.query}"

    def delete_prefix(self, prefix: str) -> None:
        self.ensure_bucket()
        for obj in self._client.list_objects(self.bucket, prefix=prefix, recursive=True):
            if obj.object_name is not None:
                self._client.remove_object(self.bucket, obj.object_name)


@lru_cache
def get_storage() -> ObjectStorage:
    settings = get_settings()
    return ObjectStorage(
        endpoint=settings.s3_endpoint,
        public_endpoint=settings.s3_public_endpoint,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
        bucket=settings.s3_bucket,
    )


def reset_storage() -> None:
    get_storage.cache_clear()
