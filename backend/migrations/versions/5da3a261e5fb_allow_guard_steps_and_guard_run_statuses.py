"""allow guard steps and guard run statuses

Revision ID: 5da3a261e5fb
Revises: d16a59a75080
Create Date: 2026-12-20 01:20:51.837924

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "5da3a261e5fb"
down_revision: str | Sequence[str] | None = "d16a59a75080"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


OLD_STATUSES = "'running', 'succeeded', 'max_steps', 'failed'"
NEW_STATUSES = OLD_STATUSES + ", 'loop_detected', 'timeout', 'waiting_approval'"


def upgrade() -> None:
    """Allow guard steps and the run statuses guards produce."""
    op.drop_constraint("steps_kind_valid", "steps", type_="check")
    op.create_check_constraint(
        "steps_kind_valid", "steps", "kind IN ('llm', 'tool', 'guard')"
    )
    op.drop_constraint("runs_status_valid", "runs", type_="check")
    op.create_check_constraint(
        "runs_status_valid", "runs", f"status IN ({NEW_STATUSES})"
    )


def downgrade() -> None:
    """Remove guard rows and statuses, then restore the original constraints."""
    op.execute("DELETE FROM steps WHERE kind = 'guard'")
    op.execute(
        "UPDATE runs SET status = 'failed' "
        "WHERE status IN ('loop_detected', 'timeout', 'waiting_approval')"
    )
    op.drop_constraint("steps_kind_valid", "steps", type_="check")
    op.create_check_constraint("steps_kind_valid", "steps", "kind IN ('llm', 'tool')")
    op.drop_constraint("runs_status_valid", "runs", type_="check")
    op.create_check_constraint(
        "runs_status_valid", "runs", f"status IN ({OLD_STATUSES})"
    )
