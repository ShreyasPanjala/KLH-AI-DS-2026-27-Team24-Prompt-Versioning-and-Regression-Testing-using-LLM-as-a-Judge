"""Batch execution and evaluation orchestration service."""

from datetime import datetime, timezone
from sqlalchemy.orm import Session, selectinload

from backend.config import settings
from backend.database import SessionLocal
from backend.models import (
    CriterionScore,
    ExecutionRun,
    GeneratedResponse,
    JudgeEvaluation,
    PromptVersion,
    TestCase,
    TestCollection,
)
from backend.schemas import ExecutionRunCreate
from backend.services.judge_service import evaluate_response
from backend.services.llm_client import generate_completion


def _resolve_provider_and_model(
    provider: str | None,
    model: str | None,
    is_judge: bool = False,
) -> tuple[str, str]:
    if is_judge:
        resolved_provider = (provider or settings.default_judge_provider).lower().strip()
        if model:
            resolved_model = model.strip()
        elif resolved_provider == "groq":
            resolved_model = settings.default_groq_judge_model
        else:
            resolved_model = settings.default_gemini_judge_model
        return resolved_provider, resolved_model

    resolved_provider = (provider or settings.default_llm_provider).lower().strip()
    if model:
        resolved_model = model.strip()
    elif resolved_provider == "groq":
        resolved_model = settings.default_groq_model
    else:
        resolved_model = settings.default_gemini_model
    return resolved_provider, resolved_model


def format_generator_user_input(
    input_query: str,
    reference_context: str,
    include_reference_context: bool,
) -> str:
    """Build the generator user message consistently across all prompt versions."""
    if include_reference_context and (reference_context or "").strip():
        return f"Context:\n{reference_context.strip()}\n\nCustomer query:\n{input_query}"
    return input_query


def create_execution_run_record(db: Session, payload: ExecutionRunCreate) -> ExecutionRun:
    version = db.query(PromptVersion).filter(PromptVersion.id == payload.prompt_version_id).first()
    if not version:
        raise LookupError(f"PromptVersion {payload.prompt_version_id} not found.")

    collection = (
        db.query(TestCollection)
        .options(selectinload(TestCollection.test_cases))
        .filter(TestCollection.id == payload.collection_id)
        .first()
    )
    if not collection:
        raise LookupError(f"TestCollection {payload.collection_id} not found.")

    active_cases = [tc for tc in collection.test_cases if tc.is_active]
    if not active_cases:
        raise ValueError(f"TestCollection '{collection.name}' has no active test cases.")

    gen_provider, gen_model = _resolve_provider_and_model(payload.generator_provider, payload.generator_model, False)
    judge_provider, judge_model = _resolve_provider_and_model(payload.judge_provider, payload.judge_model, True)
    if payload.include_reference_context is None:
        include_ref_ctx = any((tc.reference_context or "").strip() for tc in active_cases)
    else:
        include_ref_ctx = bool(payload.include_reference_context)

    run = ExecutionRun(
        prompt_version_id=version.id,
        collection_id=collection.id,
        generator_provider=gen_provider,
        generator_model=gen_model,
        judge_provider=judge_provider,
        judge_model=judge_model,
        temperature=payload.temperature,
        include_reference_context=include_ref_ctx,
        status="RUNNING",
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def _persist_evaluation(db: Session, response_row: GeneratedResponse, scored: dict) -> JudgeEvaluation:
    result = scored["result"]
    existing = db.query(JudgeEvaluation).filter(JudgeEvaluation.response_id == response_row.id).first()
    if existing:
        db.delete(existing)
        db.flush()

    evaluation = JudgeEvaluation(
        response_id=response_row.id,
        weighted_score=scored["weighted_score"],
        critical_failure=scored["critical_failure"],
        passed=scored["passed"],
        issues_json=result.issues,
        summary_reason=result.summary_reason,
        raw_judge_json=scored["raw_judge_json"],
        judge_model_used=scored.get("judge_model_used", ""),
        used_fallback=bool(scored.get("used_fallback", False)),
    )
    db.add(evaluation)
    db.flush()

    for criterion_name, (score, weight, justification) in scored["criterion_scores"].items():
        db.add(
            CriterionScore(
                evaluation_id=evaluation.id,
                criterion_name=criterion_name,
                score=score,
                weight=weight,
                justification=justification,
            )
        )

    response_row.evaluation = evaluation
    return evaluation


def execute_run_sync(db: Session, run_id: int) -> ExecutionRun:
    """Execute all active test cases in a run and evaluate each with the LLM judge."""
    run = (
        db.query(ExecutionRun)
        .options(
            selectinload(ExecutionRun.prompt_version),
            selectinload(ExecutionRun.collection).selectinload(TestCollection.test_cases),
        )
        .filter(ExecutionRun.id == run_id)
        .first()
    )
    if not run:
        raise LookupError(f"ExecutionRun {run_id} not found.")

    active_cases = [tc for tc in run.collection.test_cases if tc.is_active]
    errors: list[str] = []
    success_count = 0

    for test_case in active_cases:
        response_row = GeneratedResponse(
            run_id=run.id,
            test_case_id=test_case.id,
            prompt_snapshot=run.prompt_version.content,
            test_input_snapshot=test_case.input_query,
            status="RUNNING",
        )
        db.add(response_row)
        db.commit()
        db.refresh(response_row)

        try:
            gen_user_input = format_generator_user_input(
                input_query=test_case.input_query,
                reference_context=test_case.reference_context,
                include_reference_context=run.include_reference_context,
            )
            completion = generate_completion(
                system_prompt=run.prompt_version.content,
                user_input=gen_user_input,
                provider=run.generator_provider,
                model=run.generator_model,
                temperature=run.temperature,
            )
            response_row.response_text = completion.text
            response_row.latency_ms = completion.latency_ms
            response_row.token_count = completion.token_count
            response_row.status = "GENERATED"
            db.commit()
        except Exception as exc:
            response_row.status = "GENERATION_ERROR"
            response_row.error_message = f"{type(exc).__name__}: {exc}"
            errors.append(f"TC {test_case.id}: {response_row.error_message}")
            db.commit()
            continue

        try:
            scored = evaluate_response(
                user_question=test_case.input_query,
                candidate_answer=response_row.response_text,
                reference_context=test_case.reference_context,
                expected_output=test_case.expected_output,
                evaluation_criteria=test_case.evaluation_criteria,
                judge_provider=run.judge_provider,
                judge_model=run.judge_model,
            )
            _persist_evaluation(db, response_row, scored)
            response_row.status = "COMPLETED"
            success_count += 1
            db.commit()
        except Exception as exc:
            response_row.status = "JUDGE_ERROR"
            response_row.error_message = f"{type(exc).__name__}: {exc}"
            errors.append(f"TC {test_case.id} judge: {response_row.error_message}")
            db.commit()

    if success_count == len(active_cases):
        run.status = "COMPLETED"
    elif success_count > 0:
        run.status = "COMPLETED_WITH_ERRORS"
    else:
        run.status = "FAILED"

    run.error_summary = "\n".join(errors)
    run.completed_at = datetime.now(timezone.utc)
    db.commit()
    return get_run_detail(db, run.id)


def execute_run_background(run_id: int) -> None:
    """Background task entrypoint creating its own DB session with failure recovery."""
    db = SessionLocal()
    try:
        execute_run_sync(db, run_id)
    except Exception as exc:
        db.rollback()
        run = db.query(ExecutionRun).filter(ExecutionRun.id == run_id).first()
        if run and run.status == "RUNNING":
            run.status = "FAILED"
            err_msg = f"Background execution crashed: {type(exc).__name__}: {exc}"
            run.error_summary = f"{run.error_summary}\n{err_msg}".strip() if run.error_summary else err_msg
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        db.close()


def reconcile_interrupted_runs(db: Session) -> int:
    """Mark any runs left in RUNNING state (e.g., after process crash/restart) as FAILED."""
    stale_runs = db.query(ExecutionRun).filter(ExecutionRun.status == "RUNNING").all()
    if not stale_runs:
        return 0

    now = datetime.now(timezone.utc)
    for run in stale_runs:
        stale_resps = (
            db.query(GeneratedResponse)
            .filter(
                GeneratedResponse.run_id == run.id,
                GeneratedResponse.status.in_(["PENDING", "RUNNING", "GENERATED"]),
            )
            .all()
        )
        for resp in stale_resps:
            resp.status = "GENERATION_ERROR"
            if not resp.error_message:
                resp.error_message = "Run interrupted by server restart before completion."

        run.status = "FAILED"
        restart_note = "Run interrupted by server restart while in RUNNING state."
        run.error_summary = f"{run.error_summary}\n{restart_note}".strip() if run.error_summary else restart_note
        run.completed_at = now

    db.commit()
    return len(stale_runs)


def _recompute_run_status(db: Session, run: ExecutionRun) -> None:
    """Recompute ExecutionRun status and error_summary from its persisted response rows."""
    db.flush()
    responses = (
        db.query(GeneratedResponse)
        .options(selectinload(GeneratedResponse.evaluation))
        .filter(GeneratedResponse.run_id == run.id)
        .all()
    )
    if not responses:
        run.status = "FAILED"
        run.error_summary = "No responses recorded."
        run.completed_at = datetime.now(timezone.utc)
        return

    completed = [r for r in responses if r.status == "COMPLETED" and r.evaluation is not None]
    errors = [
        f"TC {r.test_case_id} ({r.status}): {r.error_message}"
        for r in responses
        if r.status != "COMPLETED" or r.evaluation is None
    ]
    if len(completed) == len(responses):
        run.status = "COMPLETED"
    elif len(completed) > 0:
        run.status = "COMPLETED_WITH_ERRORS"
    else:
        run.status = "FAILED"

    run.error_summary = "\n".join(errors)
    if run.completed_at is None:
        run.completed_at = datetime.now(timezone.utc)


def judge_single_response(db: Session, response_id: int) -> JudgeEvaluation:
    """Evaluate a stored GeneratedResponse ONLY if its evaluation is missing or JUDGE_ERROR."""
    response_row = (
        db.query(GeneratedResponse)
        .options(
            selectinload(GeneratedResponse.test_case),
            selectinload(GeneratedResponse.run),
            selectinload(GeneratedResponse.evaluation).selectinload(JudgeEvaluation.criterion_scores),
        )
        .filter(GeneratedResponse.id == response_id)
        .first()
    )
    if not response_row:
        raise LookupError(f"GeneratedResponse {response_id} not found.")

    if response_row.evaluation is not None and response_row.status == "COMPLETED":
        return response_row.evaluation

    if not response_row.response_text.strip():
        raise ValueError("Cannot evaluate an empty generated response.")

    tc: TestCase = response_row.test_case
    run: ExecutionRun = response_row.run

    try:
        scored = evaluate_response(
            user_question=response_row.test_input_snapshot,
            candidate_answer=response_row.response_text,
            reference_context=tc.reference_context,
            expected_output=tc.expected_output,
            evaluation_criteria=tc.evaluation_criteria,
            judge_provider=run.judge_provider,
            judge_model=run.judge_model,
        )
    except Exception as exc:
        response_row.status = "JUDGE_ERROR"
        response_row.error_message = f"{type(exc).__name__}: {exc}"
        _recompute_run_status(db, run)
        db.commit()
        raise ValueError(response_row.error_message) from exc

    evaluation = _persist_evaluation(db, response_row, scored)
    response_row.status = "COMPLETED"
    response_row.error_message = ""
    db.flush()
    _recompute_run_status(db, run)
    db.commit()
    return (
        db.query(JudgeEvaluation)
        .options(selectinload(JudgeEvaluation.criterion_scores))
        .filter(JudgeEvaluation.id == evaluation.id)
        .first()
    )


def rejudge_run_errors(db: Session, run_id: int) -> ExecutionRun:
    """Re-run the judge ONLY on responses in a run with missing evaluation or JUDGE_ERROR."""
    run = (
        db.query(ExecutionRun)
        .options(
            selectinload(ExecutionRun.responses).selectinload(GeneratedResponse.evaluation),
            selectinload(ExecutionRun.responses).selectinload(GeneratedResponse.test_case),
        )
        .filter(ExecutionRun.id == run_id)
        .first()
    )
    if not run:
        raise LookupError(f"ExecutionRun {run_id} not found.")

    for response_row in run.responses:
        # Preserve successful evaluations untouched
        if response_row.evaluation is not None and response_row.status == "COMPLETED":
            continue
        # Only re-judge responses that actually have generated text (JUDGE_ERROR or missing eval)
        if response_row.status == "GENERATION_ERROR" or not (response_row.response_text or "").strip():
            continue

        tc = response_row.test_case
        try:
            scored = evaluate_response(
                user_question=response_row.test_input_snapshot,
                candidate_answer=response_row.response_text,
                reference_context=tc.reference_context if tc else "",
                expected_output=tc.expected_output if tc else "",
                evaluation_criteria=tc.evaluation_criteria if tc else "",
                judge_provider=run.judge_provider,
                judge_model=run.judge_model,
            )
            _persist_evaluation(db, response_row, scored)
            response_row.status = "COMPLETED"
            response_row.error_message = ""
            db.flush()
        except Exception as exc:
            response_row.status = "JUDGE_ERROR"
            response_row.error_message = f"{type(exc).__name__}: {exc}"
            db.flush()

    _recompute_run_status(db, run)
    db.commit()
    return get_run_detail(db, run.id)


def get_run_detail(db: Session, run_id: int) -> ExecutionRun | None:
    return (
        db.query(ExecutionRun)
        .options(
            selectinload(ExecutionRun.responses)
            .selectinload(GeneratedResponse.evaluation)
            .selectinload(JudgeEvaluation.criterion_scores)
        )
        .filter(ExecutionRun.id == run_id)
        .first()
    )
