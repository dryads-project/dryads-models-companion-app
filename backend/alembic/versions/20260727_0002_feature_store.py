"""Feature store spine and supporting tables (PROJECT_BRIEF.md §3.2).

One table holds everything any model produces; sources, jobs, assets, and
simulations stay thin.

Revision ID: 0002
Revises: 0001
Create Date: 2026-07-27

"""
from collections.abc import Sequence

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE sources (
          id           UUID PRIMARY KEY,
          kind         TEXT NOT NULL,
          uri          TEXT NOT NULL,
          filename     TEXT,
          content_type TEXT,
          size_bytes   BIGINT,
          created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE jobs (
          id          UUID PRIMARY KEY,
          model_id    TEXT NOT NULL,
          source_id   UUID NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
          status      TEXT NOT NULL DEFAULT 'queued',
          params      JSONB NOT NULL DEFAULT '{}',
          progress    REAL NOT NULL DEFAULT 0,
          error       TEXT,
          created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
          started_at  TIMESTAMPTZ,
          finished_at TIMESTAMPTZ
        )
        """
    )
    op.execute("CREATE INDEX jobs_status_idx ON jobs (status)")
    op.execute("CREATE INDEX jobs_model_idx ON jobs (model_id)")
    op.execute(
        """
        CREATE TABLE features (
          id           BIGSERIAL PRIMARY KEY,
          job_id       UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
          model_id     TEXT NOT NULL,
          kind         TEXT NOT NULL,
          class_id     INTEGER,
          class_name   TEXT,
          confidence   REAL,
          geom         geometry(Geometry, 4326),
          pixel_bbox   JSONB,
          frame_index  INTEGER,
          t            TIMESTAMPTZ,
          t_end        TIMESTAMPTZ,
          attrs        JSONB NOT NULL DEFAULT '{}'
        )
        """
    )
    op.execute("CREATE INDEX features_geom_idx ON features USING GIST (geom)")
    op.execute("CREATE INDEX features_job_t_idx ON features (job_id, t)")
    op.execute("CREATE INDEX features_job_class_idx ON features (job_id, class_id)")
    op.execute(
        """
        CREATE TABLE assets (
          id           UUID PRIMARY KEY,
          job_id       UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
          kind         TEXT NOT NULL,
          s3_key       TEXT NOT NULL,
          content_type TEXT,
          created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX assets_job_idx ON assets (job_id)")
    op.execute(
        """
        CREATE TABLE simulations (
          id         UUID PRIMARY KEY,
          job_id     UUID NOT NULL UNIQUE REFERENCES jobs(id) ON DELETE CASCADE,
          model_id   TEXT NOT NULL,
          params     JSONB NOT NULL DEFAULT '{}',
          created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE simulations")
    op.execute("DROP TABLE assets")
    op.execute("DROP TABLE features")
    op.execute("DROP TABLE jobs")
    op.execute("DROP TABLE sources")
