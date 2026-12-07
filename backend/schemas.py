"""Pydantic v2 schemas for LLM-as-a-Judge output and REST API contracts."""

from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _strip_if_str(value):
    return value.strip() if isinstance(value, str) else value


# ---------- LLM-as-a-Judge Structured Output Schemas ----------

CRITERION_WEIGHTS: dict[str, float] = {
    "accuracy": 0.30,
    "instruction_compliance": 0.25,
    "critical_errors": 0.20,
    "relevance": 0.15,
    "clarity": 0.10,
}


class CriterionReasons(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accuracy: str
    relevance: str
    clarity: str
    instruction_compliance: str
    critical_errors: str


class JudgeResult(BaseModel):
    """Strict structured JSON schema returned by the LLM judge."""

    model_config = ConfigDict(extra="forbid")

    accuracy: int = Field(ge=0, le=10)
    relevance: int = Field(ge=0, le=10)
    clarity: int = Field(ge=0, le=10)
    instruction_compliance: int = Field(ge=0, le=10)
    critical_errors: int = Field(ge=0, le=10)
    critical_failure: bool
    issues: list[str]
    criterion_reasons: CriterionReasons
    summary_reason: str


# ---------- Prompt & Version Schemas ----------

class PromptVersionCreate(BaseModel):
    content: str = Field(min_length=1)
    change_note: str = ""

    @field_validator("content", mode="before")
    @classmethod
    def _strip_content(cls, v):
        return _strip_if_str(v)


class PromptVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    prompt_id: int
    version_number: int
    content: str
    change_note: str
    created_at: datetime


class PromptCreate(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    description: str = ""
    initial_content: str | None = Field(default=None, min_length=1)
    change_note: str = "Initial version"

    @field_validator("name", "initial_content", mode="before")
    @classmethod
    def _strip_text_fields(cls, v):
        return _strip_if_str(v)


class PromptUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=150)
    description: str | None = None

    @field_validator("name", mode="before")
    @classmethod
    def _strip_name(cls, v):
        return _strip_if_str(v)


class PromptOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str
    created_at: datetime
    versions: list[PromptVersionOut] = Field(default_factory=list)


class DiffLineOut(BaseModel):
    line_type: str
    content: str


class PromptDiffOut(BaseModel):
    prompt_id: int
    prompt_name: str
    v1_id: int
    v1_number: int
    v2_id: int
    v2_number: int
    unified_diff: str
    added_lines: int
    removed_lines: int
    lines: list[DiffLineOut]


# ---------- Test Collection & Test Case Schemas ----------

class TestCaseCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    input_query: str = Field(min_length=1)
    reference_context: str = ""
    expected_output: str = ""
    evaluation_criteria: str = ""
    tags: list[str] = Field(default_factory=list)

    @field_validator("title", "input_query", mode="before")
    @classmethod
    def _strip_required_fields(cls, v):
        return _strip_if_str(v)


class TestCaseUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    input_query: str | None = Field(default=None, min_length=1)
    reference_context: str | None = None
    expected_output: str | None = None
    evaluation_criteria: str | None = None
    tags: list[str] | None = None
    is_active: bool | None = None

    @field_validator("title", "input_query", mode="before")
    @classmethod
    def _strip_optional_fields(cls, v):
        return _strip_if_str(v)


class TestCaseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    collection_id: int
    title: str
    input_query: str
    reference_context: str
    expected_output: str
    evaluation_criteria: str
    tags_json: list[str]
    is_active: bool
    created_at: datetime


class TestCollectionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    description: str = ""

    @field_validator("name", mode="before")
    @classmethod
    def _strip_name(cls, v):
        return _strip_if_str(v)


class TestCollectionUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=150)
    description: str | None = None

    @field_validator("name", mode="before")
    @classmethod
    def _strip_name(cls, v):
        return _strip_if_str(v)


class TestCollectionImport(BaseModel):
    cases: list[TestCaseCreate]


class TestCollectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str
    created_at: datetime
    test_cases: list[TestCaseOut] = Field(default_factory=list)


# ---------- Execution Run & Judge Evaluation Schemas ----------

class ExecutionRunCreate(BaseModel):
    prompt_version_id: int
    collection_id: int
    generator_provider: str | None = None
    generator_model: str | None = None
    judge_provider: str | None = None
    judge_model: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    include_reference_context: bool | None = None
    run_async: bool = False


class CriterionScoreOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    criterion_name: str
    score: int
    weight: float
    justification: str


class JudgeEvaluationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    response_id: int
    weighted_score: float
    critical_failure: bool
    passed: bool
    issues_json: list[str]
    summary_reason: str
    judge_model_used: str = ""
    used_fallback: bool = False
    evaluated_at: datetime
    criterion_scores: list[CriterionScoreOut] = Field(default_factory=list)


class GeneratedResponseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    test_case_id: int
    prompt_snapshot: str
    test_input_snapshot: str
    response_text: str
    latency_ms: int
    token_count: int
    status: str
    error_message: str
    created_at: datetime
    evaluation: JudgeEvaluationOut | None = None


class ExecutionRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    prompt_version_id: int
    collection_id: int
    generator_provider: str
    generator_model: str
    judge_provider: str
    judge_model: str
    temperature: float
    include_reference_context: bool = True
    status: str
    error_summary: str
    started_at: datetime
    completed_at: datetime | None = None
    responses: list[GeneratedResponseOut] = Field(default_factory=list)


class ExecutionRunSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    prompt_version_id: int
    collection_id: int
    generator_provider: str
    generator_model: str
    judge_provider: str
    judge_model: str
    temperature: float
    include_reference_context: bool = True
    status: str
    started_at: datetime
    completed_at: datetime | None = None
    prompt_name: str = ""
    version_number: int = 0
    collection_name: str = ""
    avg_weighted_score: float | None = None
    pass_rate: float | None = None
    total_cases: int = 0
    completed_cases: int = 0
    evaluated_cases: int = 0
    passed_cases: int = 0
    errored_cases: int = 0
    pass_rate_display: str = ""
    avg_score_label: str = ""


class SingleJudgeRequest(BaseModel):
    response_id: int


# ---------- Regression Comparison Schemas ----------

class RegressionThresholds(BaseModel):
    overall_drop_threshold: float = Field(default=-0.5, le=0.0)
    criterion_drop_threshold: int = Field(default=-2, le=0)
    fail_on_new_critical_error: bool = True
    min_pass_score: float = Field(default=7.0, ge=0.0, le=10.0)


class RegressionCompareRequest(BaseModel):
    baseline_run_id: int
    candidate_run_id: int
    thresholds: RegressionThresholds = Field(default_factory=RegressionThresholds)


class RegressionCaseResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    test_case_id: int
    test_case_title: str
    baseline_score: float
    candidate_score: float
    score_delta: float
    criterion_deltas_json: dict
    baseline_passed: bool
    candidate_passed: bool
    classification: str
    regressed_criteria_json: list[str]


class RegressionReportOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    baseline_run_id: int
    candidate_run_id: int
    baseline_version_id: int
    candidate_version_id: int
    thresholds_json: dict
    baseline_avg_score: float
    candidate_avg_score: float
    avg_score_delta: float
    baseline_pass_rate: float
    candidate_pass_rate: float
    regressed_count: int
    improved_count: int
    unchanged_count: int
    critical_regression_count: int
    errored_count: int = 0
    errored_case_ids: list[int] = Field(default_factory=list)
    baseline_errored_count: int = 0
    candidate_errored_count: int = 0
    baseline_errored_case_ids: list[int] = Field(default_factory=list)
    candidate_errored_case_ids: list[int] = Field(default_factory=list)
    aligned_case_count: int = 0
    baseline_total_cases: int = 0
    candidate_total_cases: int = 0
    baseline_evaluated_cases: int = 0
    candidate_evaluated_cases: int = 0
    baseline_passed_count: int = 0
    candidate_passed_count: int = 0
    completeness_status: str = "COMPLETE"
    aligned_avg_label: str = ""
    baseline_pass_rate_display: str = ""
    candidate_pass_rate_display: str = ""
    overall_status: str
    warnings_json: list[str]
    parity_warnings: list[str] = Field(default_factory=list)
    created_at: datetime
    case_results: list[RegressionCaseResultOut] = Field(default_factory=list)
