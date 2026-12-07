"""API endpoints for Regression Comparison and Report Export."""

import csv
import io
import json

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session, selectinload

from backend.database import get_db
from backend.models import ExecutionRun, GeneratedResponse, RegressionReport
from backend.schemas import RegressionCompareRequest, RegressionReportOut
from backend.services.regression_service import (
    CollectionMismatchError,
    compare_runs,
    get_regression_report,
)

router = APIRouter(prefix="/regressions", tags=["Regression Testing"])


def _sanitize_csv_cell(value):
    """Neutralize CSV formula injection on string cells starting with =, +, -, or @."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
        return f"'{value}"
    return value


@router.post("/compare", response_model=RegressionReportOut, status_code=status.HTTP_201_CREATED)
def compare_runs_endpoint(payload: RegressionCompareRequest, db: Session = Depends(get_db)):
    try:
        return compare_runs(
            db,
            baseline_run_id=payload.baseline_run_id,
            candidate_run_id=payload.candidate_run_id,
            thresholds=payload.thresholds,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except CollectionMismatchError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("", response_model=list[RegressionReportOut])
def list_regressions_endpoint(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    return (
        db.query(RegressionReport)
        .options(selectinload(RegressionReport.case_results))
        .order_by(RegressionReport.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


@router.get("/{report_id}", response_model=RegressionReportOut)
def get_regression_endpoint(report_id: int, db: Session = Depends(get_db)):
    report = get_regression_report(db, report_id)
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Regression report not found.")
    return report


def _judge_model_map_for_run(db: Session, run_id: int) -> dict[int, str]:
    run = (
        db.query(ExecutionRun)
        .options(selectinload(ExecutionRun.responses).selectinload(GeneratedResponse.evaluation))
        .filter(ExecutionRun.id == run_id)
        .first()
    )
    if not run:
        return {}
    default_label = f"{run.judge_provider}/{run.judge_model}"
    mapping: dict[int, str] = {}
    for resp in run.responses:
        if resp.evaluation is not None:
            mapping[resp.test_case_id] = resp.evaluation.judge_model_used or default_label
    return mapping


@router.get("/{report_id}/export")
def export_regression_endpoint(
    report_id: int,
    format: str = Query(default="json", pattern="^(json|csv)$"),
    db: Session = Depends(get_db),
):
    report = get_regression_report(db, report_id)
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Regression report not found.")

    base_judges = _judge_model_map_for_run(db, report.baseline_run_id)
    cand_judges = _judge_model_map_for_run(db, report.candidate_run_id)

    if format == "json":
        payload = RegressionReportOut.model_validate(report).model_dump(mode="json")
        for case_item in payload.get("case_results", []):
            tc_id = case_item["test_case_id"]
            case_item["baseline_judge_model_used"] = base_judges.get(tc_id, "")
            case_item["candidate_judge_model_used"] = cand_judges.get(tc_id, "")
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f"attachment; filename=regression_report_{report_id}.json"},
        )

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Report Summary", _sanitize_csv_cell(f"Report #{report.id}")])
    writer.writerow(["Completeness", _sanitize_csv_cell(report.completeness_status)])
    writer.writerow(["Overall Status", _sanitize_csv_cell(report.overall_status)])
    writer.writerow(
        [
            "Aligned Average",
            _sanitize_csv_cell(
                f"{report.baseline_avg_score} -> {report.candidate_avg_score} ({report.avg_score_delta:+.2f}) "
                f"[{report.aligned_avg_label or f'aligned over {report.aligned_case_count} common evaluated cases'}]"
            ),
        ]
    )
    writer.writerow(["Baseline Pass Rate", _sanitize_csv_cell(report.baseline_pass_rate_display)])
    writer.writerow(["Candidate Pass Rate", _sanitize_csv_cell(report.candidate_pass_rate_display)])
    writer.writerow(["Errored Count", report.errored_count])
    writer.writerow(
        [
            "Parity Warnings",
            _sanitize_csv_cell("; ".join(report.parity_warnings) if report.parity_warnings else "None"),
        ]
    )
    writer.writerow([])
    writer.writerow(
        [
            "test_case_id",
            "test_case_title",
            "baseline_score",
            "candidate_score",
            "score_delta",
            "baseline_passed",
            "candidate_passed",
            "classification",
            "regressed_criteria",
            "baseline_judge_model_used",
            "candidate_judge_model_used",
        ]
    )
    for case in report.case_results:
        writer.writerow(
            [
                _sanitize_csv_cell(case.test_case_id),
                _sanitize_csv_cell(case.test_case_title),
                _sanitize_csv_cell(case.baseline_score),
                _sanitize_csv_cell(case.candidate_score),
                _sanitize_csv_cell(case.score_delta),
                _sanitize_csv_cell(case.baseline_passed),
                _sanitize_csv_cell(case.candidate_passed),
                _sanitize_csv_cell(case.classification),
                _sanitize_csv_cell("; ".join(case.regressed_criteria_json)),
                _sanitize_csv_cell(base_judges.get(case.test_case_id, "")),
                _sanitize_csv_cell(cand_judges.get(case.test_case_id, "")),
            ]
        )

    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=regression_report_{report_id}.csv"},
    )
