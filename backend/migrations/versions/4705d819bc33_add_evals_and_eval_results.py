"""add evals and eval results

Revision ID: 4705d819bc33
Revises: 58f56a4a9e92
Create Date: 2026-12-20 20:35:04.281494

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "4705d819bc33"
down_revision: str | Sequence[str] | None = "58f56a4a9e92"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# Adds evals and their per-case results, so scores and failure labels outlive the terminal.
def upgrade() -> None:
    op.create_table(
        "evals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("dataset", sa.String(length=100), nullable=False),
        sa.Column("agent_version_id", sa.Integer(), nullable=False),
        sa.Column("judge_model", sa.String(length=200), nullable=True),
        sa.Column("case_count", sa.Integer(), nullable=False),
        sa.Column("passed", sa.Integer(), nullable=True),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["agent_version_id"],
            ["agent_versions.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "eval_results",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("eval_id", sa.Uuid(), nullable=False),
        sa.Column("case_id", sa.String(length=100), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("scores", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("failure_label", sa.String(length=30), nullable=True),
        sa.Column("failure_step", sa.Integer(), nullable=True),
        sa.Column("failure_detail", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "failure_label IN ('incomplete', 'loop', 'wrong_tool', 'bad_args', 'hallucinated_success', 'wrong_output')",
            name="eval_results_label_valid",
        ),
        sa.CheckConstraint(
            "passed = (failure_label IS NULL)", name="eval_results_failed_has_label"
        ),
        sa.ForeignKeyConstraint(["eval_id"], ["evals.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("eval_id", "case_id", name="eval_results_case_unique"),
    )
    op.create_index(
        op.f("ix_eval_results_run_id"), "eval_results", ["run_id"], unique=False
    )


# Drops both eval tables; the runs they point at stay.
def downgrade() -> None:
    op.drop_index(op.f("ix_eval_results_run_id"), table_name="eval_results")
    op.drop_table("eval_results")
    op.drop_table("evals")
