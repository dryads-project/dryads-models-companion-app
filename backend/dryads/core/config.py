from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, sourced exclusively from DRYADS_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="DRYADS_")

    database_url: str = "postgresql+asyncpg://dryads:dryads@localhost:5432/dryads"
    redis_url: str = "redis://localhost:6379/0"

    s3_endpoint: str = "http://localhost:9000"
    # Where *browsers* fetch stored files from. None (the default) serves them
    # through the app's own address under /storage/ (proxied to object storage
    # by the frontend's nginx), which works however the app is reached —
    # another host name, a forwarded port, a reverse proxy. Set it only to hand
    # browsers a direct object-storage URL instead.
    s3_public_endpoint: str | None = None
    s3_access_key: str = "dryads"
    s3_secret_key: str = "dryads-minio"
    s3_bucket: str = "dryads"

    models_dir: str = "/models"

    # Static rasters for fire evolution simulation (user weather comes with the
    # request — nothing is fetched live). Defaults are the shipped demo data.
    dem_path: str = "/data/demo/dem.tif"
    landcover_path: str = "/data/demo/landcover.tif"

    # When None the API is open (the default).
    api_token: str | None = None

    # Default XYZ basemap tile URL for the frontend maps. None (the shipped
    # default) keeps the deployment fully air-gapped; setting it is the
    # operator's own choice of network source (§1). Users can still override
    # per-browser in the map UI.
    basemap_url: str | None = None

    log_level: str = "INFO"

    @field_validator("api_token", "basemap_url", "s3_public_endpoint", mode="before")
    @classmethod
    def _empty_string_is_none(cls, value: str | None) -> str | None:
        # Compose passes "" when the variable is unset; that means "not set".
        if value is not None and value.strip() == "":
            return None
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
