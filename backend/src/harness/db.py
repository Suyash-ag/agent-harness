import os
import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

DEFAULT_DATABASE_URL = "postgresql+asyncpg://harness:harness@localhost:5432/harness"


# Reads the database URL from the environment, falling back to the docker-compose Postgres.
def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


# Creates the async engine and a session factory whose objects stay readable after commit.
def make_sessions(url: str | None = None) -> tuple[AsyncEngine, async_sessionmaker]:
    engine = create_async_engine(url or database_url())
    return engine, async_sessionmaker(engine, expire_on_commit=False)


# Shared base class: every table below registers itself on Base.metadata.
class Base(DeclarativeBase):
    pass


# One agent configuration (model + prompt + tool schemas), stored once and shared by every run that uses it.
class AgentVersion(Base):
    __tablename__ = "agent_versions"

    id: Mapped[int] = mapped_column(primary_key=True)
    config_hash: Mapped[str] = mapped_column(String(64), unique=True)
    model: Mapped[str] = mapped_column(String(200))
    system_prompt: Mapped[str] = mapped_column(Text)
    tools: Mapped[list] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# One execution of one task: its outcome, and when it started and ended.
class Run(Base):
    __tablename__ = "runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'succeeded', 'max_steps', 'failed', "
            "'loop_detected', 'timeout', 'waiting_approval')",
            name="runs_status_valid",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    agent_version_id: Mapped[int] = mapped_column(ForeignKey("agent_versions.id"))
    task: Mapped[str] = mapped_column(Text)
    max_steps: Mapped[int]
    status: Mapped[str] = mapped_column(String(20), default="running")
    final_answer: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# One event inside a run, in order: a model call (llm), a tool call (tool), or a guard event (guard).
# A tool row with output NULL was started but never finished: the process died while the tool ran.
class Step(Base):
    __tablename__ = "steps"
    __table_args__ = (
        UniqueConstraint("run_id", "seq", name="steps_run_seq_unique"),
        CheckConstraint("kind IN ('llm', 'tool', 'guard')", name="steps_kind_valid"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"))
    seq: Mapped[int]
    kind: Mapped[str] = mapped_column(String(10))
    input: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    output: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    error_kind: Mapped[str | None] = mapped_column(String(30))
    latency_ms: Mapped[int]
    tokens_in: Mapped[int | None]
    tokens_out: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# One eval: a dataset run against one agent version; passed stays NULL until every case is scored.
class Eval(Base):
    __tablename__ = "evals"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    dataset: Mapped[str] = mapped_column(String(100))
    agent_version_id: Mapped[int] = mapped_column(ForeignKey("agent_versions.id"))
    judge_model: Mapped[str | None] = mapped_column(String(200))
    case_count: Mapped[int]
    passed: Mapped[int | None]
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# One case of an eval: its run, every score, and, when it failed, the failure label and the turn that caused it.
class EvalResult(Base):
    __tablename__ = "eval_results"
    __table_args__ = (
        UniqueConstraint("eval_id", "case_id", name="eval_results_case_unique"),
        CheckConstraint(
            "failure_label IN ('incomplete', 'loop', 'wrong_tool', 'bad_args', "
            "'hallucinated_success', 'wrong_output')",
            name="eval_results_label_valid",
        ),
        CheckConstraint(
            "passed = (failure_label IS NULL)", name="eval_results_failed_has_label"
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    eval_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("evals.id", ondelete="CASCADE")
    )
    case_id: Mapped[str] = mapped_column(String(100))
    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("runs.id", ondelete="CASCADE"), index=True
    )
    passed: Mapped[bool] = mapped_column(Boolean)
    scores: Mapped[list] = mapped_column(JSONB)
    failure_label: Mapped[str | None] = mapped_column(String(30))
    failure_step: Mapped[int | None]
    failure_detail: Mapped[str | None] = mapped_column(Text)
