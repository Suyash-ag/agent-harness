"""add benchmarks, job queue and agent runtime

Revision ID: d35fb377f6e7
Revises: 4705d819bc33
Create Date: 2026-12-20 21:05:22.016418

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d35fb377f6e7"
down_revision: str | Sequence[str] | None = "4705d819bc33"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# Adds benchmarks, the jobs queue, evals.benchmark_id, and the runtime each agent version runs on.
def upgrade() -> None:
    op.create_table(
        "benchmarks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("dataset", sa.String(length=100), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "jobs",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("kind", sa.String(length=10), nullable=False),
        sa.Column("eval_id", sa.Uuid(), nullable=True),
        sa.Column("case_id", sa.String(length=100), nullable=True),
        sa.Column("run_id", sa.Uuid(), nullable=True),
        sa.Column(
            "status", sa.String(length=10), server_default="queued", nullable=False
        ),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "(kind = 'case' AND eval_id IS NOT NULL AND case_id IS NOT NULL) OR (kind = 'resume' AND run_id IS NOT NULL)",
            name="jobs_kind_has_target",
        ),
        sa.CheckConstraint("kind IN ('case', 'resume')", name="jobs_kind_valid"),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'done', 'failed')",
            name="jobs_status_valid",
        ),
        sa.ForeignKeyConstraint(["eval_id"], ["evals.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_jobs_eval_id"), "jobs", ["eval_id"], unique=False)
    op.create_index(
        "ix_jobs_queued",
        "jobs",
        ["id"],
        unique=False,
        postgresql_where=sa.text("status = 'queued'"),
    )
    op.add_column(
        "agent_versions",
        sa.Column(
            "runtime", sa.String(length=20), server_default="ollama", nullable=False
        ),
    )
    op.create_check_constraint(
        "agent_versions_runtime_valid",
        "agent_versions",
        "runtime IN ('ollama', 'langgraph')",
    )
    op.add_column("evals", sa.Column("benchmark_id", sa.Uuid(), nullable=True))
    op.create_index(
        op.f("ix_evals_benchmark_id"), "evals", ["benchmark_id"], unique=False
    )
    op.create_foreign_key(
        "evals_benchmark_id_fkey",
        "evals",
        "benchmarks",
        ["benchmark_id"],
        ["id"],
        ondelete="CASCADE",
    )


# Drops the queue and benchmarks; every existing agent version was an ollama one before this.
def downgrade() -> None:
    op.drop_constraint("evals_benchmark_id_fkey", "evals", type_="foreignkey")
    op.drop_index(op.f("ix_evals_benchmark_id"), table_name="evals")
    op.drop_column("evals", "benchmark_id")
    op.drop_constraint("agent_versions_runtime_valid", "agent_versions", type_="check")
    op.drop_column("agent_versions", "runtime")
    op.drop_index(
        "ix_jobs_queued",
        table_name="jobs",
        postgresql_where=sa.text("status = 'queued'"),
    )
    op.drop_index(op.f("ix_jobs_eval_id"), table_name="jobs")
    op.drop_table("jobs")
    op.drop_table("benchmarks")
