"""Assets gain a frame index so the Analyze workspace can scrub per-frame
originals and overlays without parsing object keys.

Revision ID: 0003
Revises: 0002
Create Date: 2026-07-27

"""
from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE assets ADD COLUMN frame_index INTEGER")


def downgrade() -> None:
    op.execute("ALTER TABLE assets DROP COLUMN frame_index")
