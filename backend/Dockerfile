FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# rasterio's bundled GDAL needs libexpat at runtime; slim images ship without it.
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch: the plain PyPI wheel drags the full CUDA stack (~2.5 GB);
# the CPU index keeps the image lean. worker-gpu (compose.gpu.yaml) swaps this.
RUN pip install "torch>=2.3" --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY dryads ./dryads
COPY alembic.ini ./
COPY alembic ./alembic
COPY tests ./tests

RUN pip install -e ".[dev]"

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn dryads.api.app:app --host 0.0.0.0 --port 8000"]
