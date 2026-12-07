"""CLI CI/CD regression gate for comparing two stored prompt evaluation runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.database import SessionLocal, init_db
from backend.schemas import RegressionThresholds
from backend.services.regression_service import CollectionMismatchError, compare_runs


def _parse_thresholds(args: argparse.Namespace) -> RegressionThresholds:
    payload: dict = {}
    if args.thresholds:
        raw = args.thresholds.strip()
        candidate_path = Path(raw)
        if candidate_path.is_file():
            payload = json.loads(candidate_path.read_text(encoding="utf-8"))
        else:
            payload = json.loads(raw)

    if args.overall_drop_threshold is not None:
        payload["overall_drop_threshold"] = args.overall_drop_threshold
    if args.criterion_drop_threshold is not None:
        payload["criterion_drop_threshold"] = args.criterion_drop_threshold
    if args.min_pass_score is not None:
        payload["min_pass_score"] = args.min_pass_score
    if args.no_fail_on_critical:
        payload["fail_on_new_critical_error"] = False

    return RegressionThresholds(**payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run prompt regression gate comparing baseline vs candidate execution runs."
    )
    parser.add_argument("--baseline-run", type=int, required=True, help="Baseline ExecutionRun ID")
    parser.add_argument("--candidate-run", type=int, required=True, help="Candidate ExecutionRun ID")
    parser.add_argument(
        "--thresholds",
        type=str,
        default=None,
        help="Optional JSON string or JSON file path overriding RegressionThresholds.",
    )
    parser.add_argument("--overall-drop-threshold", type=float, default=None)
    parser.add_argument("--criterion-drop-threshold", type=int, default=None)
    parser.add_argument("--min-pass-score", type=float, default=None)
    parser.add_argument(
        "--no-fail-on-critical",
        action="store_true",
        help="Do not fail the gate solely on new critical errors.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print compact JSON summary in addition to standard gate output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        thresholds = _parse_thresholds(args)
    except Exception as exc:
        print(f"ERROR: Invalid thresholds configuration: {exc}", file=sys.stderr)
        return 1

    init_db()
    db = SessionLocal()
    try:
        report = compare_runs(
            db,
            baseline_run_id=args.baseline_run,
            candidate_run_id=args.candidate_run,
            thresholds=thresholds,
        )
    except (LookupError, CollectionMismatchError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()

    regressed_cases = [
        c for c in report.case_results if c.classification in ("REGRESSED", "CRITICAL_REGRESSION")
    ]
    print(f"Regression Gate Report #{report.id}")
    print(f"Baseline Run #{report.baseline_run_id} vs Candidate Run #{report.candidate_run_id}")
    print(f"Overall Status : {report.overall_status}")
    print(f"Completeness   : {report.completeness_status}")
    print(
        f"Aligned Avg    : {report.baseline_avg_score:.2f} -> {report.candidate_avg_score:.2f} "
        f"({report.avg_score_delta:+.2f}) [{report.aligned_avg_label}]"
    )
    print(f"Baseline Pass  : {report.baseline_pass_rate_display}")
    print(f"Candidate Pass : {report.candidate_pass_rate_display}")
    print(
        f"Case Counts    : improved={report.improved_count}, unchanged={report.unchanged_count}, "
        f"regressed={report.regressed_count}, critical={report.critical_regression_count}, "
        f"errored={report.errored_count}"
    )

    if report.errored_case_ids:
        print(f"Errored Cases  : {report.errored_case_ids}")
    if regressed_cases:
        print("Regressed Cases:")
        for case in regressed_cases:
            print(
                f"  - TC#{case.test_case_id} ({case.test_case_title}): "
                f"{case.baseline_score:.2f} -> {case.candidate_score:.2f} "
                f"({case.score_delta:+.2f}) [{case.classification}]"
            )
    if report.parity_warnings:
        print("Parity Warnings:")
        for warn in report.parity_warnings:
            print(f"  - {warn}")

    if args.json:
        print(
            json.dumps(
                {
                    "report_id": report.id,
                    "overall_status": report.overall_status,
                    "completeness_status": report.completeness_status,
                    "baseline_avg_score": report.baseline_avg_score,
                    "candidate_avg_score": report.candidate_avg_score,
                    "avg_score_delta": report.avg_score_delta,
                    "errored_count": report.errored_count,
                    "parity_warnings": report.parity_warnings,
                }
            )
        )

    return 0 if report.overall_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
