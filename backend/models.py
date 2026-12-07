"""SQLAlchemy ORM models for prompts, test cases, runs, evaluations, and regressions."""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Prompt(Base):
    """Logical prompt family that holds immutable numbered versions."""

    __tablename__ = "prompts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(150), unique=True, nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    versions: Mapped[list["PromptVersion"]] = relationship(
        back_populates="prompt",
        cascade="all, delete-orphan",
        order_by="PromptVersion.version_number",
    )


class PromptVersion(Base):
    """Immutable version of a prompt."""

    __tablename__ = "prompt_versions"
    __table_args__ = (UniqueConstraint("prompt_id", "version_number", name="uq_prompt_version_number"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    prompt_id: Mapped[int] = mapped_column(ForeignKey("prompts.id", ondelete="CASCADE"), nullable=False, index=True)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    change_note: Mapped[str] = mapped_column(String(500), default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    prompt: Mapped["Prompt"] = relationship(back_populates="versions")
    execution_runs: Mapped[list["ExecutionRun"]] = relationship(back_populates="prompt_version")


class TestCollection(Base):
    """Named collection of predefined test cases."""

    __tablename__ = "test_collections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(150), unique=True, nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    test_cases: Mapped[list["TestCase"]] = relationship(
        back_populates="collection",
        cascade="all, delete-orphan",
        order_by="TestCase.id",
    )
    execution_runs: Mapped[list["ExecutionRun"]] = relationship(back_populates="collection")


class TestCase(Base):
    """Single reusable test case inside a collection."""

    __tablename__ = "test_cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    collection_id: Mapped[int] = mapped_column(
        ForeignKey("test_collections.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    input_query: Mapped[str] = mapped_column(Text, nullable=False)
    reference_context: Mapped[str] = mapped_column(Text, default="", nullable=False)
    expected_output: Mapped[str] = mapped_column(Text, default="", nullable=False)
    evaluation_criteria: Mapped[str] = mapped_column(Text, default="", nullable=False)
    tags_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    collection: Mapped["TestCollection"] = relationship(back_populates="test_cases")
    generated_responses: Mapped[list["GeneratedResponse"]] = relationship(back_populates="test_case")


class ExecutionRun(Base):
    """Batch execution and evaluation run for one prompt version against one test collection."""

    __tablename__ = "execution_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    prompt_version_id: Mapped[int] = mapped_column(
        ForeignKey("prompt_versions.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    collection_id: Mapped[int] = mapped_column(
        ForeignKey("test_collections.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    generator_provider: Mapped[str] = mapped_column(String(50), nullable=False)
    generator_model: Mapped[str] = mapped_column(String(120), nullable=False)
    judge_provider: Mapped[str] = mapped_column(String(50), nullable=False)
    judge_model: Mapped[str] = mapped_column(String(120), nullable=False)
    temperature: Mapped[float] = mapped_column(Float, default=0.2, nullable=False)
    include_reference_context: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="PENDING", nullable=False)
    error_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    prompt_version: Mapped["PromptVersion"] = relationship(back_populates="execution_runs")
    collection: Mapped["TestCollection"] = relationship(back_populates="execution_runs")
    responses: Mapped[list["GeneratedResponse"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="GeneratedResponse.id",
    )


class GeneratedResponse(Base):
    """Generated LLM response for a single test case within a run, preserving snapshots."""

    __tablename__ = "generated_responses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("execution_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    test_case_id: Mapped[int] = mapped_column(
        ForeignKey("test_cases.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    prompt_snapshot: Mapped[str] = mapped_column(Text, nullable=False)
    test_input_snapshot: Mapped[str] = mapped_column(Text, nullable=False)
    response_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="PENDING", nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    run: Mapped["ExecutionRun"] = relationship(back_populates="responses")
    test_case: Mapped["TestCase"] = relationship(back_populates="generated_responses")
    evaluation: Mapped["JudgeEvaluation | None"] = relationship(
        back_populates="response",
        cascade="all, delete-orphan",
        uselist=False,
    )


class JudgeEvaluation(Base):
    """Structured LLM-as-a-Judge evaluation record for a generated response."""

    __tablename__ = "judge_evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    response_id: Mapped[int] = mapped_column(
        ForeignKey("generated_responses.id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    weighted_score: Mapped[float] = mapped_column(Float, nullable=False)
    critical_failure: Mapped[bool] = mapped_column(Boolean, nullable=False)
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    issues_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    summary_reason: Mapped[str] = mapped_column(Text, nullable=False)
    raw_judge_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    judge_model_used: Mapped[str] = mapped_column(String(150), default="", nullable=False)
    used_fallback: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    response: Mapped["GeneratedResponse"] = relationship(back_populates="evaluation")
    criterion_scores: Mapped[list["CriterionScore"]] = relationship(
        back_populates="evaluation",
        cascade="all, delete-orphan",
        order_by="CriterionScore.id",
    )


class CriterionScore(Base):
    """Normalized per-criterion score and justification for an evaluation."""

    __tablename__ = "criterion_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    evaluation_id: Mapped[int] = mapped_column(
        ForeignKey("judge_evaluations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    criterion_name: Mapped[str] = mapped_column(String(60), nullable=False)
    score: Mapped[int] = mapped_column(Integer, nullable=False)
    weight: Mapped[float] = mapped_column(Float, nullable=False)
    justification: Mapped[str] = mapped_column(Text, default="", nullable=False)

    evaluation: Mapped["JudgeEvaluation"] = relationship(back_populates="criterion_scores")


class RegressionReport(Base):
    """Persisted comparison report between baseline and candidate prompt runs."""

    __tablename__ = "regression_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    baseline_run_id: Mapped[int] = mapped_column(
        ForeignKey("execution_runs.id", ondelete="RESTRICT"), nullable=False
    )
    candidate_run_id: Mapped[int] = mapped_column(
        ForeignKey("execution_runs.id", ondelete="RESTRICT"), nullable=False
    )
    baseline_version_id: Mapped[int] = mapped_column(
        ForeignKey("prompt_versions.id", ondelete="RESTRICT"), nullable=False
    )
    candidate_version_id: Mapped[int] = mapped_column(
        ForeignKey("prompt_versions.id", ondelete="RESTRICT"), nullable=False
    )
    thresholds_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    baseline_avg_score: Mapped[float] = mapped_column(Float, nullable=False)
    candidate_avg_score: Mapped[float] = mapped_column(Float, nullable=False)
    avg_score_delta: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_pass_rate: Mapped[float] = mapped_column(Float, nullable=False)
    candidate_pass_rate: Mapped[float] = mapped_column(Float, nullable=False)
    regressed_count: Mapped[int] = mapped_column(Integer, nullable=False)
    improved_count: Mapped[int] = mapped_column(Integer, nullable=False)
    unchanged_count: Mapped[int] = mapped_column(Integer, nullable=False)
    critical_regression_count: Mapped[int] = mapped_column(Integer, nullable=False)
    errored_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    errored_case_ids: Mapped[list[int]] = mapped_column(JSON, default=list, nullable=False)
    baseline_errored_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    candidate_errored_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    baseline_errored_case_ids: Mapped[list[int]] = mapped_column(JSON, default=list, nullable=False)
    candidate_errored_case_ids: Mapped[list[int]] = mapped_column(JSON, default=list, nullable=False)
    aligned_case_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    baseline_total_cases: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    candidate_total_cases: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    baseline_evaluated_cases: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    candidate_evaluated_cases: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    baseline_passed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    candidate_passed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completeness_status: Mapped[str] = mapped_column(String(20), default="COMPLETE", nullable=False)
    aligned_avg_label: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    baseline_pass_rate_display: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    candidate_pass_rate_display: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    overall_status: Mapped[str] = mapped_column(String(40), nullable=False)
    warnings_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    parity_warnings: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    case_results: Mapped[list["RegressionCaseResult"]] = relationship(
        back_populates="report",
        cascade="all, delete-orphan",
        order_by="RegressionCaseResult.id",
    )


class RegressionCaseResult(Base):
    """Per-test-case regression comparison row inside a RegressionReport."""

    __tablename__ = "regression_case_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    report_id: Mapped[int] = mapped_column(
        ForeignKey("regression_reports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    test_case_id: Mapped[int] = mapped_column(
        ForeignKey("test_cases.id", ondelete="RESTRICT"), nullable=False
    )
    test_case_title: Mapped[str] = mapped_column(String(200), nullable=False)
    baseline_score: Mapped[float] = mapped_column(Float, nullable=False)
    candidate_score: Mapped[float] = mapped_column(Float, nullable=False)
    score_delta: Mapped[float] = mapped_column(Float, nullable=False)
    criterion_deltas_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    baseline_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    candidate_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    classification: Mapped[str] = mapped_column(String(30), nullable=False)
    regressed_criteria_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)

    report: Mapped["RegressionReport"] = relationship(back_populates="case_results")
