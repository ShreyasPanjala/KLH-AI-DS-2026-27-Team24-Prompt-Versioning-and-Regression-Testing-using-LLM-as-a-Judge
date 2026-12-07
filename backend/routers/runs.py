"""API endpoints for Execution Runs and LLM-as-a-Judge Evaluations."""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session, selectinload

from backend.database import get_db
from backend.models import ExecutionRun, GeneratedResponse, PromptVersion
from backend.schemas import (
    ExecutionRunCreate,
    ExecutionRunOut,
    ExecutionRunSummaryOut,
    JudgeEvaluationOut,
    SingleJudgeRequest,
)
from backend.services.executor import (
    create_execution_run_record,
    execute_run_background,
    execute_run_sync,
    get_run_detail,
    judge_single_response,
    rejudge_run_errors,
)

router = APIRouter(tags=["Execution & Evaluation"])


@router.post("/runs", response_model=ExecutionRunOut, status_code=status.HTTP_201_CREATED)
def create_and_run_endpoint(
    payload: ExecutionRunCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    try:
        run = create_execution_run_record(db, payload)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if payload.run_async:
        background_tasks.add_task(execute_run_background, run.id)
        return get_run_detail(db, run.id)

    return execute_run_sync(db, run.id)


@router.get("/runs", response_model=list[ExecutionRunSummaryOut])
def list_runs_endpoint(
    prompt_version_id: int | None = Query(default=None),
    collection_id: int | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    query = (
        db.query(ExecutionRun)
        .options(
            selectinload(ExecutionRun.prompt_version).selectinload(PromptVersion.prompt),
            selectinload(ExecutionRun.collection),
            selectinload(ExecutionRun.responses).selectinload(GeneratedResponse.evaluation),
        )
        .order_by(ExecutionRun.started_at.desc())
    )
    if prompt_version_id is not None:
        query = query.filter(ExecutionRun.prompt_version_id == prompt_version_id)
    if collection_id is not None:
        query = query.filter(ExecutionRun.collection_id == collection_id)

    runs = query.offset(offset).limit(limit).all()
    summaries: list[ExecutionRunSummaryOut] = []

    for run in runs:
        total_cases = len(run.responses)
        evals = [r.evaluation for r in run.responses if r.evaluation is not None]
        evaluated_cases = len(evals)
        errored_cases = total_cases - evaluated_cases
        passed_cases = sum(1 for e in evals if e.passed)
        avg_score = round(sum(e.weighted_score for e in evals) / evaluated_cases, 2) if evals else None
        pass_rate = round((passed_cases / total_cases) * 100.0, 1) if total_cases > 0 else None

        if total_cases == 0:
            pass_rate_display = "0/0 passed"
        elif errored_cases > 0:
            pass_rate_display = f"{passed_cases}/{total_cases} passed ({pass_rate}%), {errored_cases} not evaluated"
        else:
            pass_rate_display = f"{passed_cases}/{total_cases} passed ({pass_rate}%)"

        avg_score_label = (
            f"{avg_score}/10 (over {evaluated_cases}/{total_cases} evaluated)"
            if avg_score is not None
            else f"N/A (0/{total_cases} evaluated)"
        )

        summaries.append(
            ExecutionRunSummaryOut(
                id=run.id,
                prompt_version_id=run.prompt_version_id,
                collection_id=run.collection_id,
                generator_provider=run.generator_provider,
                generator_model=run.generator_model,
                judge_provider=run.judge_provider,
                judge_model=run.judge_model,
                temperature=run.temperature,
                include_reference_context=run.include_reference_context,
                status=run.status,
                started_at=run.started_at,
                completed_at=run.completed_at,
                prompt_name=run.prompt_version.prompt.name if run.prompt_version and run.prompt_version.prompt else "",
                version_number=run.prompt_version.version_number if run.prompt_version else 0,
                collection_name=run.collection.name if run.collection else "",
                avg_weighted_score=avg_score,
                pass_rate=pass_rate,
                total_cases=total_cases,
                completed_cases=evaluated_cases,
                evaluated_cases=evaluated_cases,
                passed_cases=passed_cases,
                errored_cases=errored_cases,
                pass_rate_display=pass_rate_display,
                avg_score_label=avg_score_label,
            )
        )
    return summaries


@router.get("/runs/{run_id}", response_model=ExecutionRunOut)
def get_run_endpoint(run_id: int, db: Session = Depends(get_db)):
    run = get_run_detail(db, run_id)
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Execution run not found.")
    return run


@router.post("/runs/{run_id}/rejudge-errors", response_model=ExecutionRunOut)
def rejudge_run_errors_endpoint(run_id: int, db: Session = Depends(get_db)):
    try:
        return rejudge_run_errors(db, run_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/evaluations/judge", response_model=JudgeEvaluationOut)
def judge_response_endpoint(payload: SingleJudgeRequest, db: Session = Depends(get_db)):
    try:
        return judge_single_response(db, payload.response_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
