"""Regression comparison engine analyzing stored evaluations across prompt versions."""

from sqlalchemy.orm import Session, selectinload

from backend.models import (
    ExecutionRun,
    GeneratedResponse,
    JudgeEvaluation,
    RegressionCaseResult,
    RegressionReport,
)
from backend.schemas import RegressionThresholds


class CollectionMismatchError(ValueError):
    """Raised when comparing two runs from different test collections."""


def classify_case_regression(
    baseline_weighted: float,
    candidate_weighted: float,
    baseline_criteria: dict[str, int],
    candidate_criteria: dict[str, int | None],
    baseline_critical: bool,
    candidate_critical: bool,
    baseline_passed: bool,
    candidate_passed: bool,
    thresholds: RegressionThresholds,
) -> dict:
    """Pure deterministic classifier comparing baseline vs candidate evaluations for one test case."""
    score_delta = round(candidate_weighted - baseline_weighted, 2)
    criterion_deltas: dict[str, dict[str, int | float | str | None]] = {}
    regressed_criteria: list[str] = []
    missing_criteria: list[str] = []

    for criterion, base_val in baseline_criteria.items():
        if criterion not in candidate_criteria or candidate_criteria[criterion] is None:
            missing_criteria.append(criterion)
            criterion_deltas[criterion] = {
                "baseline": base_val,
                "candidate": "MISSING",
                "delta": None,
                "status": "MISSING",
            }
            continue

        cand_val = int(candidate_criteria[criterion])
        delta = cand_val - base_val
        criterion_deltas[criterion] = {
            "baseline": base_val,
            "candidate": cand_val,
            "delta": delta,
        }
        if delta < thresholds.criterion_drop_threshold:
            regressed_criteria.append(criterion)

    new_critical_failure = (not baseline_critical) and candidate_critical
    raw_cand_crit = candidate_criteria.get("critical_errors")
    cand_crit_score = int(raw_cand_crit) if raw_cand_crit is not None else 10

    if missing_criteria:
        classification = "ERROR"
    elif thresholds.fail_on_new_critical_error and (
        new_critical_failure or (baseline_passed and not candidate_passed and cand_crit_score <= 5)
    ):
        classification = "CRITICAL_REGRESSION"
    elif (
        score_delta < thresholds.overall_drop_threshold
        or len(regressed_criteria) > 0
        or (baseline_passed and not candidate_passed)
    ):
        classification = "REGRESSED"
    elif (not baseline_passed and candidate_passed) or (
        score_delta >= 0.5 and len(regressed_criteria) == 0 and not candidate_critical
    ):
        classification = "IMPROVED"
    else:
        classification = "UNCHANGED"

    return {
        "score_delta": score_delta,
        "criterion_deltas": criterion_deltas,
        "regressed_criteria": regressed_criteria,
        "missing_criteria": missing_criteria,
        "classification": classification,
    }


def _partition_run_responses(
    run: ExecutionRun,
) -> tuple[dict[int, tuple[GeneratedResponse, JudgeEvaluation]], list[int]]:
    """Separate evaluated test cases from errored/unevaluated test cases in a run."""
    evaluated: dict[int, tuple[GeneratedResponse, JudgeEvaluation]] = {}
    errored_case_ids: list[int] = []
    for resp in run.responses:
        if resp.evaluation is not None:
            evaluated[resp.test_case_id] = (resp, resp.evaluation)
        else:
            errored_case_ids.append(resp.test_case_id)
    return evaluated, sorted(set(errored_case_ids))


def compare_runs(
    db: Session,
    baseline_run_id: int,
    candidate_run_id: int,
    thresholds: RegressionThresholds | None = None,
) -> RegressionReport:
    """Compare two stored ExecutionRuns against identical test cases and save a RegressionReport."""
    if baseline_run_id == candidate_run_id:
        raise ValueError("Baseline run and candidate run must be different runs.")

    resolved_thresholds = thresholds or RegressionThresholds()

    def _load_run(rid: int) -> ExecutionRun | None:
        return (
            db.query(ExecutionRun)
            .options(
                selectinload(ExecutionRun.responses)
                .selectinload(GeneratedResponse.evaluation)
                .selectinload(JudgeEvaluation.criterion_scores),
                selectinload(ExecutionRun.responses).selectinload(GeneratedResponse.test_case),
            )
            .filter(ExecutionRun.id == rid)
            .first()
        )

    base_run = _load_run(baseline_run_id)
    cand_run = _load_run(candidate_run_id)

    if not base_run or not cand_run:
        raise LookupError("Both baseline and candidate execution runs must exist.")

    if base_run.status in ("RUNNING", "PENDING") or cand_run.status in ("RUNNING", "PENDING"):
        raise ValueError(
            "Cannot compare runs while either run is still in progress "
            f"(baseline={base_run.status}, candidate={cand_run.status}). Wait for completion first."
        )

    if base_run.collection_id != cand_run.collection_id:
        raise CollectionMismatchError(
            f"Cannot compare runs from different test collections "
            f"(baseline collection_id={base_run.collection_id}, candidate collection_id={cand_run.collection_id})."
        )

    base_map, base_errored_ids = _partition_run_responses(base_run)
    cand_map, cand_errored_ids = _partition_run_responses(cand_run)

    common_case_ids = sorted(set(base_map.keys()) & set(cand_map.keys()))
    all_initial_errored = sorted(set(base_errored_ids) | set(cand_errored_ids))
    if not common_case_ids and not all_initial_errored:
        raise ValueError("No overlapping evaluated test cases found between the two runs.")

    resolved_thresholds_dict = resolved_thresholds.model_dump()
    existing_candidates = (
        db.query(RegressionReport)
        .filter(
            RegressionReport.baseline_run_id == baseline_run_id,
            RegressionReport.candidate_run_id == candidate_run_id,
        )
        .order_by(RegressionReport.id.desc())
        .all()
    )
    for existing in existing_candidates:
        if (
            existing.thresholds_json == resolved_thresholds_dict
            and existing.aligned_case_count == len(common_case_ids)
            and existing.baseline_evaluated_cases == len(base_map)
            and existing.candidate_evaluated_cases == len(cand_map)
            and existing.baseline_total_cases == len(base_run.responses)
            and existing.candidate_total_cases == len(cand_run.responses)
        ):
            return get_regression_report(db, existing.id)

    warnings: list[str] = []
    parity_warnings: list[str] = []

    if (
        base_run.generator_provider != cand_run.generator_provider
        or base_run.generator_model != cand_run.generator_model
    ):
        parity_warnings.append(
            f"Generator model differs: baseline={base_run.generator_provider}/{base_run.generator_model} "
            f"vs candidate={cand_run.generator_provider}/{cand_run.generator_model}."
        )
    if base_run.temperature != cand_run.temperature:
        parity_warnings.append(
            f"Generator temperature differs: baseline={base_run.temperature} vs candidate={cand_run.temperature}."
        )
    if (
        base_run.judge_provider != cand_run.judge_provider
        or base_run.judge_model != cand_run.judge_model
    ):
        parity_warnings.append(
            f"Judge model differs: baseline={base_run.judge_provider}/{base_run.judge_model} "
            f"vs candidate={cand_run.judge_provider}/{cand_run.judge_model}."
        )
    if base_run.include_reference_context != cand_run.include_reference_context:
        parity_warnings.append(
            f"Context grounding differs: baseline include_reference_context={base_run.include_reference_context} "
            f"vs candidate include_reference_context={cand_run.include_reference_context}."
        )
    warnings.extend(parity_warnings)

    if base_errored_ids:
        warnings.append(
            f"Baseline run #{base_run.id} has {len(base_errored_ids)} errored/unevaluated test case(s): "
            f"{base_errored_ids}."
        )
    if cand_errored_ids:
        warnings.append(
            f"Candidate run #{cand_run.id} has {len(cand_errored_ids)} errored/unevaluated test case(s): "
            f"{cand_errored_ids}."
        )

    only_base = sorted(set(base_map.keys()) - set(cand_map.keys()) - set(cand_errored_ids))
    only_cand = sorted(set(cand_map.keys()) - set(base_map.keys()) - set(base_errored_ids))
    if only_base or only_cand:
        warnings.append(
            f"Excluded unaligned test cases missing from one run: "
            f"baseline_only={only_base}, candidate_only={only_cand}."
        )

    case_rows: list[RegressionCaseResult] = []
    base_scores: list[float] = []
    cand_scores: list[float] = []
    base_passes = 0
    cand_passes = 0
    regressed_count = 0
    improved_count = 0
    unchanged_count = 0
    critical_regression_count = 0
    missing_criterion_case_ids: list[int] = []

    for tc_id in common_case_ids:
        base_resp, base_eval = base_map[tc_id]
        _, cand_eval = cand_map[tc_id]

        base_criteria = {cs.criterion_name: cs.score for cs in base_eval.criterion_scores}
        cand_criteria = {cs.criterion_name: cs.score for cs in cand_eval.criterion_scores}

        base_passed_thresh = (
            base_eval.weighted_score >= resolved_thresholds.min_pass_score
            and not base_eval.critical_failure
            and base_criteria.get("critical_errors", 10) >= 6
        )
        cand_crit_val = cand_criteria.get("critical_errors")
        cand_passed_thresh = (
            cand_eval.weighted_score >= resolved_thresholds.min_pass_score
            and not cand_eval.critical_failure
            and cand_crit_val is not None
            and cand_crit_val >= 6
        )

        outcome = classify_case_regression(
            baseline_weighted=base_eval.weighted_score,
            candidate_weighted=cand_eval.weighted_score,
            baseline_criteria=base_criteria,
            candidate_criteria=cand_criteria,
            baseline_critical=base_eval.critical_failure,
            candidate_critical=cand_eval.critical_failure,
            baseline_passed=base_passed_thresh,
            candidate_passed=cand_passed_thresh,
            thresholds=resolved_thresholds,
        )

        if outcome["missing_criteria"]:
            missing_criterion_case_ids.append(tc_id)
            warnings.append(
                f"Test case {tc_id} candidate evaluation is missing criterion score(s): "
                f"{outcome['missing_criteria']}."
            )

        classification = outcome["classification"]
        if classification == "ERROR":
            pass
        elif classification == "CRITICAL_REGRESSION":
            critical_regression_count += 1
            regressed_count += 1
        elif classification == "REGRESSED":
            regressed_count += 1
        elif classification == "IMPROVED":
            improved_count += 1
        else:
            unchanged_count += 1

        base_scores.append(base_eval.weighted_score)
        cand_scores.append(cand_eval.weighted_score)
        if base_passed_thresh:
            base_passes += 1
        if cand_passed_thresh and not outcome["missing_criteria"]:
            cand_passes += 1

        case_rows.append(
            RegressionCaseResult(
                test_case_id=tc_id,
                test_case_title=base_resp.test_case.title if base_resp.test_case else f"TC-{tc_id}",
                baseline_score=base_eval.weighted_score,
                candidate_score=cand_eval.weighted_score,
                score_delta=outcome["score_delta"],
                criterion_deltas_json=outcome["criterion_deltas"],
                baseline_passed=base_passed_thresh,
                candidate_passed=cand_passed_thresh and not outcome["missing_criteria"],
                classification=classification,
                regressed_criteria_json=outcome["regressed_criteria"],
            )
        )

    effective_cand_errored = sorted(set(cand_errored_ids) | set(missing_criterion_case_ids))
    all_errored_case_ids = sorted(set(base_errored_ids) | set(effective_cand_errored))
    errored_count = len(all_errored_case_ids)

    n = len(common_case_ids)
    if n > 0:
        base_avg = round(sum(base_scores) / n, 2)
        cand_avg = round(sum(cand_scores) / n, 2)
        avg_delta = round(cand_avg - base_avg, 2)
    else:
        base_avg = 0.0
        cand_avg = 0.0
        avg_delta = 0.0

    def _eval_passed_with_thresholds(ev: JudgeEvaluation, tc_id: int, missing_ids: set[int]) -> bool:
        if tc_id in missing_ids:
            return False
        crit_map = {cs.criterion_name: cs.score for cs in ev.criterion_scores}
        crit_val = crit_map.get("critical_errors")
        return (
            ev.weighted_score >= resolved_thresholds.min_pass_score
            and not ev.critical_failure
            and crit_val is not None
            and crit_val >= 6
        )

    base_total_cases = len(base_run.responses)
    cand_total_cases = len(cand_run.responses)
    base_evaluated_cases = len(base_map)
    cand_evaluated_cases = len(cand_map) - len(missing_criterion_case_ids)
    base_passed_count = sum(
        1 for tc_id, (_, ev) in base_map.items() if _eval_passed_with_thresholds(ev, tc_id, set())
    )
    cand_passed_count = sum(
        1
        for tc_id, (_, ev) in cand_map.items()
        if _eval_passed_with_thresholds(ev, tc_id, set(missing_criterion_case_ids))
    )

    base_pass_rate = round((base_passed_count / base_total_cases) * 100.0, 1) if base_total_cases > 0 else 0.0
    cand_pass_rate = round((cand_passed_count / cand_total_cases) * 100.0, 1) if cand_total_cases > 0 else 0.0

    def _format_pass_display(passed: int, total: int, rate: float, errored: int) -> str:
        if total == 0:
            return "0/0 passed"
        if errored > 0:
            return f"{passed}/{total} passed ({rate}%), {errored} not evaluated"
        return f"{passed}/{total} passed ({rate}%)"

    baseline_pass_rate_display = _format_pass_display(
        base_passed_count, base_total_cases, base_pass_rate, len(base_errored_ids)
    )
    candidate_pass_rate_display = _format_pass_display(
        cand_passed_count, cand_total_cases, cand_pass_rate, len(effective_cand_errored)
    )
    aligned_avg_label = f"aligned over {n} common evaluated cases"
    completeness_status = "COMPLETE" if errored_count == 0 else "INCOMPLETE"

    if errored_count > 0:
        overall_status = "INCOMPLETE"
    elif critical_regression_count > 0:
        overall_status = "FAIL (CRITICAL)"
    elif regressed_count > 0 or avg_delta < resolved_thresholds.overall_drop_threshold:
        overall_status = "FAIL (REGRESSION)"
    else:
        overall_status = "PASS"

    report = RegressionReport(
        baseline_run_id=base_run.id,
        candidate_run_id=cand_run.id,
        baseline_version_id=base_run.prompt_version_id,
        candidate_version_id=cand_run.prompt_version_id,
        thresholds_json=resolved_thresholds.model_dump(),
        baseline_avg_score=base_avg,
        candidate_avg_score=cand_avg,
        avg_score_delta=avg_delta,
        baseline_pass_rate=base_pass_rate,
        candidate_pass_rate=cand_pass_rate,
        regressed_count=regressed_count,
        improved_count=improved_count,
        unchanged_count=unchanged_count,
        critical_regression_count=critical_regression_count,
        errored_count=errored_count,
        errored_case_ids=all_errored_case_ids,
        baseline_errored_count=len(base_errored_ids),
        candidate_errored_count=len(effective_cand_errored),
        baseline_errored_case_ids=base_errored_ids,
        candidate_errored_case_ids=effective_cand_errored,
        aligned_case_count=n,
        baseline_total_cases=base_total_cases,
        candidate_total_cases=cand_total_cases,
        baseline_evaluated_cases=base_evaluated_cases,
        candidate_evaluated_cases=cand_evaluated_cases,
        baseline_passed_count=base_passed_count,
        candidate_passed_count=cand_passed_count,
        completeness_status=completeness_status,
        aligned_avg_label=aligned_avg_label,
        baseline_pass_rate_display=baseline_pass_rate_display,
        candidate_pass_rate_display=candidate_pass_rate_display,
        overall_status=overall_status,
        warnings_json=warnings,
        parity_warnings=parity_warnings,
        case_results=case_rows,
    )

    db.add(report)
    db.commit()
    return get_regression_report(db, report.id)


def get_regression_report(db: Session, report_id: int) -> RegressionReport | None:
    return (
        db.query(RegressionReport)
        .options(selectinload(RegressionReport.case_results))
        .filter(RegressionReport.id == report_id)
        .first()
    )
