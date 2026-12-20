"""allow unfinished tool steps

Revision ID: 58f56a4a9e92
Revises: 5da3a261e5fb
Create Date: 2026-12-20 17:27:37.513003

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "58f56a4a9e92"
down_revision: str | Sequence[str] | None = "5da3a261e5fb"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# Lets a tool row be written before the tool runs, with output filled in when it finishes.
def upgrade() -> None:
    op.alter_column(
        "steps",
        "output",
        existing_type=postgresql.JSONB(astext_type=sa.Text()),
        nullable=True,
    )


# Unfinished tool rows can't exist under NOT NULL, so they are deleted first.
def downgrade() -> None:
    op.execute("DELETE FROM steps WHERE output IS NULL")
    op.alter_column(
        "steps",
        "output",
        existing_type=postgresql.JSONB(astext_type=sa.Text()),
        nullable=False,
    )
