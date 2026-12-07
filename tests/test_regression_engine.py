"""Tests for the regression comparison engine, thresholds, and hidden regression detection."""

from backend.models import (
    CriterionScore,
    ExecutionRun,
    GeneratedResponse,
    JudgeEvaluation,
    Prompt,
    PromptVersion,
    TestCase,
    TestCollection,
)
from backend.schemas import CRITERION_WEIGHTS, RegressionThresholds
from backend.services.regression_service import classify_case_regression, compare_runs


def test_classify_case_detects_criterion_drop_and_critical_regression():
    thresholds = RegressionThresholds()

    regressed = classify_case_regression(
        baseline_weighted=8.5,
        candidate_weighted=5.9,
        baseline_criteria={"accuracy": 9, "instruction_compliance": 9, "critical_errors": 10, "relevance": 8, "clarity": 9},
        candidate_criteria={"accuracy": 7, "instruction_compliance": 4, "critical_errors": 8, "relevance": 7, "clarity": 6},
        baseline_critical=False,
        candidate_critical=False,
        baseline_passed=True,
        candidate_passed=False,
        thresholds=thresholds,
    )
    assert regressed["classification"] == "REGRESSED"
    assert regressed["score_delta"] == -2.6
    assert "instruction_compliance" in regressed["regressed_criteria"]
    assert "clarity" in regressed["regressed_criteria"]

    critical = classify_case_regression(
        baseline_weighted=8.0,
        candidate_weighted=7.5,
        baseline_criteria={"accuracy": 8, "instruction_compliance": 8, "critical_errors": 10, "relevance": 8, "clarity": 8},
        candidate_criteria={"accuracy": 9, "instruction_compliance": 9, "critical_errors": 2, "relevance": 9, "clarity": 9},
        baseline_critical=False,
        candidate_critical=True,
        baseline_passed=True,
        candidate_passed=False,
        thresholds=thresholds,
    )
    assert critical["classification"] == "CRITICAL_REGRESSION"


def test_higher_average_score_still_detects_single_case_regression(db_session):
    prompt = Prompt(name="Demo Prompt", description="")
    db_session.add(prompt)
    db_session.flush()

    v1 = PromptVersion(prompt_id=prompt.id, version_number=1, content="v1", change_note="v1")
    v2 = PromptVersion(prompt_id=prompt.id, version_number=2, content="v2", change_note="v2")
    col = TestCollection(name="Demo Suite", description="")
    db_session.add_all([v1, v2, col])
    db_session.flush()

    cases = [
        TestCase(collection_id=col.id, title=f"TC-{i}", input_query=f"Q{i}")
        for i in range(1, 5)
    ]
    db_session.add_all(cases)
    db_session.flush()

    run_v1 = ExecutionRun(
        prompt_version_id=v1.id,
        collection_id=col.id,
        generator_provider="groq",
        generator_model="openai/gpt-oss-20b",
        judge_provider="groq",
        judge_model="qwen/qwen3.8-27b",
        status="COMPLETED",
    )
    run_v2 = ExecutionRun(
        prompt_version_id=v2.id,
        collection_id=col.id,
        generator_provider="groq",
        generator_model="openai/gpt-oss-20b",
        judge_provider="groq",
        judge_model="qwen/qwen3.8-27b",
        status="COMPLETED",
    )
    db_session.add_all([run_v1, run_v2])
    db_session.flush()

    def _add_eval(run_id, tc, weighted, passed, crit_fail, scores_dict):
        resp = GeneratedResponse(
            run_id=run_id,
            test_case_id=tc.id,
            prompt_snapshot="snap",
            test_input_snapshot=tc.input_query,
            response_text="answer",
            status="COMPLETED",
        )
        db_session.add(resp)
        db_session.flush()
        ev = JudgeEvaluation(
            response_id=resp.id,
            weighted_score=weighted,
            critical_failure=crit_fail,
            passed=passed,
            issues_json=[],
            summary_reason="ok",
            raw_judge_json={},
        )
        db_session.add(ev)
        db_session.flush()
        for cname, s in scores_dict.items():
            db_session.add(
                CriterionScore(
                    evaluation_id=ev.id,
                    criterion_name=cname,
                    score=s,
                    weight=CRITERION_WEIGHTS[cname],
                    justification="test",
                )
            )

    # TC-1..3 improve significantly; TC-4 regresses sharply (-2.6)
    v1_data = [
        (3.5, False, True, {"accuracy": 2, "instruction_compliance": 3, "critical_errors": 1, "relevance": 7, "clarity": 8}),
        (7.2, True, False, {"accuracy": 7, "instruction_compliance": 7, "critical_errors": 9, "relevance": 7, "clarity": 6}),
        (7.8, True, False, {"accuracy": 8, "instruction_compliance": 7, "critical_errors": 9, "relevance": 8, "clarity": 7}),
        (8.5, True, False, {"accuracy": 9, "instruction_compliance": 9, "critical_errors": 9, "relevance": 8, "clarity": 9}),
    ]
    v2_data = [
        (8.8, True, False, {"accuracy": 9, "instruction_compliance": 9, "critical_errors": 10, "relevance": 8, "clarity": 9}),
        (8.6, True, False, {"accuracy": 9, "instruction_compliance": 8, "critical_errors": 10, "relevance": 9, "clarity": 9}),
        (8.4, True, False, {"accuracy": 8, "instruction_compliance": 9, "critical_errors": 9, "relevance": 8, "clarity": 8}),
        (5.9, False, False, {"accuracy": 7, "instruction_compliance": 4, "critical_errors": 8, "relevance": 6, "clarity": 5}),
    ]

    for tc, d1, d2 in zip(cases, v1_data, v2_data):
        _add_eval(run_v1.id, tc, *d1)
        _add_eval(run_v2.id, tc, *d2)
    db_session.commit()

    report = compare_runs(db_session, run_v1.id, run_v2.id)
    assert report.baseline_avg_score == 6.75
    assert report.candidate_avg_score == 7.93
    assert report.avg_score_delta > 0
    assert report.improved_count == 3
    assert report.regressed_count == 1
    assert report.overall_status == "FAIL (REGRESSION)"

    tc4_row = [r for r in report.case_results if r.test_case_title == "TC-4"][0]
    assert tc4_row.classification == "REGRESSED"
    assert "instruction_compliance" in tc4_row.regressed_criteria_json


def _seed_two_runs_for_regression(db_session, *, gen_model_b="openai/gpt-oss-20b", temp_b=0.2, judge_model_b="qwen/qwen3.8-27b"):
    prompt = Prompt(name=f"P-{gen_model_b}-{temp_b}-{judge_model_b}", description="")
    db_session.add(prompt)
    db_session.flush()

    v1 = PromptVersion(prompt_id=prompt.id, version_number=1, content="v1", change_note="v1")
    v2 = PromptVersion(prompt_id=prompt.id, version_number=2, content="v2", change_note="v2")
    col = TestCollection(name=f"C-{gen_model_b}-{temp_b}-{judge_model_b}", description="")
    db_session.add_all([v1, v2, col])
    db_session.flush()

    cases = [TestCase(collection_id=col.id, title=f"TC-{i}", input_query=f"Q{i}") for i in range(1, 3)]
    db_session.add_all(cases)
    db_session.flush()

    run_v1 = ExecutionRun(
        prompt_version_id=v1.id,
        collection_id=col.id,
        generator_provider="groq",
        generator_model="openai/gpt-oss-20b",
        judge_provider="groq",
        judge_model="qwen/qwen3.8-27b",
        temperature=0.2,
        status="COMPLETED",
    )
    run_v2 = ExecutionRun(
        prompt_version_id=v2.id,
        collection_id=col.id,
        generator_provider="groq",
        generator_model=gen_model_b,
        judge_provider="groq",
        judge_model=judge_model_b,
        temperature=temp_b,
        status="COMPLETED_WITH_ERRORS",
    )
    db_session.add_all([run_v1, run_v2])
    db_session.flush()
    return cases, run_v1, run_v2


def test_zero_threshold_tie_is_unchanged():
    thresholds = RegressionThresholds(overall_drop_threshold=0.0, criterion_drop_threshold=0)
    tie = classify_case_regression(
        baseline_weighted=8.0,
        candidate_weighted=8.0,
        baseline_criteria={"accuracy": 8, "instruction_compliance": 8, "critical_errors": 8, "relevance": 8, "clarity": 8},
        candidate_criteria={"accuracy": 8, "instruction_compliance": 8, "critical_errors": 8, "relevance": 8, "clarity": 8},
        baseline_critical=False,
        candidate_critical=False,
        baseline_passed=True,
        candidate_passed=True,
        thresholds=thresholds,
    )
    assert tie["classification"] == "UNCHANGED"
    assert tie["regressed_criteria"] == []

    small_drop = classify_case_regression(
        baseline_weighted=8.0,
        candidate_weighted=7.9,
        baseline_criteria={"accuracy": 8, "instruction_compliance": 8, "critical_errors": 8, "relevance": 8, "clarity": 8},
        candidate_criteria={"accuracy": 7, "instruction_compliance": 8, "critical_errors": 8, "relevance": 8, "clarity": 8},
        baseline_critical=False,
        candidate_critical=False,
        baseline_passed=True,
        candidate_passed=True,
        thresholds=thresholds,
    )
    assert small_drop["classification"] == "REGRESSED"
    assert small_drop["regressed_criteria"] == ["accuracy"]


def test_small_fail_to_pass_and_pass_to_fail_transitions():
    thresholds = RegressionThresholds()
    fail_to_pass = classify_case_regression(
        baseline_weighted=6.9,
        candidate_weighted=7.0,
        baseline_criteria={"accuracy": 7, "instruction_compliance": 7, "critical_errors": 7, "relevance": 7, "clarity": 6},
        candidate_criteria={"accuracy": 7, "instruction_compliance": 7, "critical_errors": 7, "relevance": 7, "clarity": 7},
        baseline_critical=False,
        candidate_critical=False,
        baseline_passed=False,
        candidate_passed=True,
        thresholds=thresholds,
    )
    assert fail_to_pass["score_delta"] == 0.1
    assert fail_to_pass["classification"] == "IMPROVED"

    pass_to_fail = classify_case_regression(
        baseline_weighted=7.1,
        candidate_weighted=6.9,
        baseline_criteria={"accuracy": 7, "instruction_compliance": 7, "critical_errors": 7, "relevance": 7, "clarity": 8},
        candidate_criteria={"accuracy": 7, "instruction_compliance": 7, "critical_errors": 7, "relevance": 7, "clarity": 6},
        baseline_critical=False,
        candidate_critical=False,
        baseline_passed=True,
        candidate_passed=False,
        thresholds=thresholds,
    )
    assert pass_to_fail["classification"] == "REGRESSED"


def test_errored_candidate_case_forces_incomplete_status(db_session):
    cases, run_v1, run_v2 = _seed_two_runs_for_regression(db_session)

    for tc in cases:
        r1 = GeneratedResponse(
            run_id=run_v1.id, test_case_id=tc.id, prompt_snapshot="v1", test_input_snapshot=tc.input_query,
            response_text="ok", status="COMPLETED",
        )
        db_session.add(r1)
        db_session.flush()
        e1 = JudgeEvaluation(
            response_id=r1.id, weighted_score=8.0, critical_failure=False, passed=True,
            issues_json=[], summary_reason="ok", raw_judge_json={},
        )
        db_session.add(e1)
        db_session.flush()
        for cname in CRITERION_WEIGHTS:
            db_session.add(CriterionScore(evaluation_id=e1.id, criterion_name=cname, score=8, weight=CRITERION_WEIGHTS[cname], justification="ok"))

    # Case 1 succeeds in candidate, Case 2 has GENERATION_ERROR (evaluation=None)
    r2_ok = GeneratedResponse(
        run_id=run_v2.id, test_case_id=cases[0].id, prompt_snapshot="v2", test_input_snapshot=cases[0].input_query,
        response_text="ok", status="COMPLETED",
    )
    r2_err = GeneratedResponse(
        run_id=run_v2.id, test_case_id=cases[1].id, prompt_snapshot="v2", test_input_snapshot=cases[1].input_query,
        response_text="", status="GENERATION_ERROR", error_message="Timeout",
    )
    db_session.add_all([r2_ok, r2_err])
    db_session.flush()
    e2_ok = JudgeEvaluation(
        response_id=r2_ok.id, weighted_score=9.0, critical_failure=False, passed=True,
        issues_json=[], summary_reason="ok", raw_judge_json={},
    )
    db_session.add(e2_ok)
    db_session.flush()
    for cname in CRITERION_WEIGHTS:
        db_session.add(CriterionScore(evaluation_id=e2_ok.id, criterion_name=cname, score=9, weight=CRITERION_WEIGHTS[cname], justification="ok"))
    db_session.commit()

    report = compare_runs(db_session, run_v1.id, run_v2.id)
    assert report.overall_status == "INCOMPLETE"
    assert report.errored_count == 1
    assert report.errored_case_ids == [cases[1].id]
    assert report.candidate_errored_count == 1
    assert report.baseline_errored_count == 0


def test_missing_candidate_criterion_marked_missing_and_incomplete(db_session):
    cases, run_v1, run_v2 = _seed_two_runs_for_regression(db_session)

    for tc in cases:
        r1 = GeneratedResponse(
            run_id=run_v1.id, test_case_id=tc.id, prompt_snapshot="v1", test_input_snapshot=tc.input_query,
            response_text="ok", status="COMPLETED",
        )
        r2 = GeneratedResponse(
            run_id=run_v2.id, test_case_id=tc.id, prompt_snapshot="v2", test_input_snapshot=tc.input_query,
            response_text="ok", status="COMPLETED",
        )
        db_session.add_all([r1, r2])
        db_session.flush()
        e1 = JudgeEvaluation(
            response_id=r1.id, weighted_score=8.0, critical_failure=False, passed=True,
            issues_json=[], summary_reason="ok", raw_judge_json={},
        )
        e2 = JudgeEvaluation(
            response_id=r2.id, weighted_score=8.0, critical_failure=False, passed=True,
            issues_json=[], summary_reason="ok", raw_judge_json={},
        )
        db_session.add_all([e1, e2])
        db_session.flush()
        for cname in CRITERION_WEIGHTS:
            db_session.add(CriterionScore(evaluation_id=e1.id, criterion_name=cname, score=8, weight=CRITERION_WEIGHTS[cname], justification="ok"))
            # Omit 'clarity' on case 1 in candidate evaluation
            if not (tc.id == cases[0].id and cname == "clarity"):
                db_session.add(CriterionScore(evaluation_id=e2.id, criterion_name=cname, score=8, weight=CRITERION_WEIGHTS[cname], justification="ok"))
    db_session.commit()

    report = compare_runs(db_session, run_v1.id, run_v2.id)
    assert report.overall_status == "INCOMPLETE"
    assert report.errored_count == 1
    assert report.errored_case_ids == [cases[0].id]
    case0 = [c for c in report.case_results if c.test_case_id == cases[0].id][0]
    assert case0.classification == "ERROR"
    assert case0.criterion_deltas_json["clarity"]["candidate"] == "MISSING"
    assert case0.criterion_deltas_json["clarity"]["status"] == "MISSING"


def test_parity_warnings_for_model_temperature_and_judge_differences(db_session):
    cases, run_v1, run_v2 = _seed_two_runs_for_regression(
        db_session,
        gen_model_b="openai/gpt-oss-120b",
        temp_b=0.7,
        judge_model_b="gemini-3.5-flash-lite",
    )
    for tc in cases:
        for run in (run_v1, run_v2):
            r = GeneratedResponse(
                run_id=run.id, test_case_id=tc.id, prompt_snapshot="p", test_input_snapshot=tc.input_query,
                response_text="ok", status="COMPLETED",
            )
            db_session.add(r)
            db_session.flush()
            e = JudgeEvaluation(
                response_id=r.id, weighted_score=8.0, critical_failure=False, passed=True,
                issues_json=[], summary_reason="ok", raw_judge_json={},
            )
            db_session.add(e)
            db_session.flush()
            for cname in CRITERION_WEIGHTS:
                db_session.add(CriterionScore(evaluation_id=e.id, criterion_name=cname, score=8, weight=CRITERION_WEIGHTS[cname], justification="ok"))
    db_session.commit()

    report = compare_runs(db_session, run_v1.id, run_v2.id)
    assert len(report.parity_warnings) == 3
    joined = " ".join(report.parity_warnings)
    assert "Generator model differs" in joined
    assert "Generator temperature differs" in joined
    assert "Judge model differs" in joined


def test_parity_warning_when_include_reference_context_differs(db_session):
    cases, run_v1, run_v2 = _seed_two_runs_for_regression(db_session)
    run_v1.include_reference_context = True
    run_v2.include_reference_context = False
    for tc in cases:
        for run in (run_v1, run_v2):
            r = GeneratedResponse(
                run_id=run.id, test_case_id=tc.id, prompt_snapshot="p", test_input_snapshot=tc.input_query,
                response_text="ok", status="COMPLETED",
            )
            db_session.add(r)
            db_session.flush()
            e = JudgeEvaluation(
                response_id=r.id, weighted_score=8.0, critical_failure=False, passed=True,
                issues_json=[], summary_reason="ok", raw_judge_json={},
            )
            db_session.add(e)
            db_session.flush()
            for cname in CRITERION_WEIGHTS:
                db_session.add(CriterionScore(evaluation_id=e.id, criterion_name=cname, score=8, weight=CRITERION_WEIGHTS[cname], justification="ok"))
    db_session.commit()

    report = compare_runs(db_session, run_v1.id, run_v2.id)
    assert any("include_reference_context" in w for w in report.parity_warnings)


def test_honest_denominator_metrics_and_complete_vs_incomplete_rules(db_session):
    cases, run_v1, run_v2 = _seed_two_runs_for_regression(db_session)

    # Case 1 passes in both; Case 2 errors in baseline (errored_count=1) even though candidate has 0 errors!
    r1_ok = GeneratedResponse(
        run_id=run_v1.id, test_case_id=cases[0].id, prompt_snapshot="v1", test_input_snapshot=cases[0].input_query,
        response_text="ok", status="COMPLETED",
    )
    r1_err = GeneratedResponse(
        run_id=run_v1.id, test_case_id=cases[1].id, prompt_snapshot="v1", test_input_snapshot=cases[1].input_query,
        response_text="ok", status="JUDGE_ERROR", error_message="err",
    )
    r2_ok1 = GeneratedResponse(
        run_id=run_v2.id, test_case_id=cases[0].id, prompt_snapshot="v2", test_input_snapshot=cases[0].input_query,
        response_text="ok", status="COMPLETED",
    )
    r2_ok2 = GeneratedResponse(
        run_id=run_v2.id, test_case_id=cases[1].id, prompt_snapshot="v2", test_input_snapshot=cases[1].input_query,
        response_text="ok", status="COMPLETED",
    )
    db_session.add_all([r1_ok, r1_err, r2_ok1, r2_ok2])
    db_session.flush()

    for resp, score in [(r1_ok, 8), (r2_ok1, 9), (r2_ok2, 9)]:
        ev = JudgeEvaluation(
            response_id=resp.id, weighted_score=float(score), critical_failure=False, passed=True,
            issues_json=[], summary_reason="ok", raw_judge_json={},
        )
        db_session.add(ev)
        db_session.flush()
        for cname in CRITERION_WEIGHTS:
            db_session.add(CriterionScore(evaluation_id=ev.id, criterion_name=cname, score=score, weight=CRITERION_WEIGHTS[cname], justification="ok"))
    db_session.commit()

    # Baseline has 1 errored case -> must NOT be COMPLETE
    incomplete_rep = compare_runs(db_session, run_v1.id, run_v2.id)
    assert incomplete_rep.completeness_status == "INCOMPLETE"
    assert incomplete_rep.overall_status == "INCOMPLETE"
    assert incomplete_rep.aligned_case_count == 1
    assert incomplete_rep.aligned_avg_label == "aligned over 1 common evaluated cases"
    assert incomplete_rep.baseline_passed_count == 1
    assert incomplete_rep.baseline_total_cases == 2
    assert incomplete_rep.baseline_pass_rate == 50.0
    assert incomplete_rep.baseline_pass_rate_display == "1/2 passed (50.0%), 1 not evaluated"
    assert incomplete_rep.candidate_pass_rate_display == "2/2 passed (100.0%)"

    # Fix baseline Case 2 so errored_count == 0 in BOTH runs -> COMPLETE & PASS
    ev_fix = JudgeEvaluation(
        response_id=r1_err.id, weighted_score=8.0, critical_failure=False, passed=True,
        issues_json=[], summary_reason="ok", raw_judge_json={},
    )
    db_session.add(ev_fix)
    db_session.flush()
    for cname in CRITERION_WEIGHTS:
        db_session.add(CriterionScore(evaluation_id=ev_fix.id, criterion_name=cname, score=8, weight=CRITERION_WEIGHTS[cname], justification="ok"))
    r1_err.status = "COMPLETED"
    db_session.commit()

    complete_rep = compare_runs(db_session, run_v1.id, run_v2.id)
    assert complete_rep.errored_count == 0
    assert complete_rep.completeness_status == "COMPLETE"
    assert complete_rep.overall_status == "PASS"
    assert complete_rep.aligned_case_count == 2
    assert complete_rep.aligned_avg_label == "aligned over 2 common evaluated cases"
    assert complete_rep.baseline_pass_rate_display == "2/2 passed (100.0%)"


def test_sqlite_migration_backfills_incomplete_reports_and_judge_model_used(tmp_path):
    from sqlalchemy import create_engine
    from backend.database import init_db

    db_file = tmp_path / "legacy_pre_phase_d.db"
    eng = create_engine(f"sqlite:///{db_file.as_posix()}", future=True)
    with eng.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE prompts (id INTEGER PRIMARY KEY, name TEXT, description TEXT, created_at TEXT)")
        conn.exec_driver_sql("CREATE TABLE prompt_versions (id INTEGER PRIMARY KEY, prompt_id INTEGER, version_number INTEGER, content TEXT, change_note TEXT, created_at TEXT)")
        conn.exec_driver_sql("CREATE TABLE test_collections (id INTEGER PRIMARY KEY, name TEXT, description TEXT, created_at TEXT)")
        conn.exec_driver_sql("CREATE TABLE test_cases (id INTEGER PRIMARY KEY, collection_id INTEGER, title TEXT, input_query TEXT, reference_context TEXT, expected_output TEXT, evaluation_criteria TEXT, tags_json JSON, is_active BOOLEAN, created_at TEXT)")
        conn.exec_driver_sql("CREATE TABLE execution_runs (id INTEGER PRIMARY KEY, prompt_version_id INTEGER, collection_id INTEGER, generator_provider TEXT, generator_model TEXT, judge_provider TEXT, judge_model TEXT, temperature FLOAT, status TEXT, error_summary TEXT, started_at TEXT, completed_at TEXT)")
        conn.exec_driver_sql("CREATE TABLE generated_responses (id INTEGER PRIMARY KEY, run_id INTEGER, test_case_id INTEGER, prompt_snapshot TEXT, test_input_snapshot TEXT, response_text TEXT, latency_ms INTEGER, token_count INTEGER, status TEXT, error_message TEXT, created_at TEXT)")
        conn.exec_driver_sql("CREATE TABLE judge_evaluations (id INTEGER PRIMARY KEY, response_id INTEGER, weighted_score FLOAT, critical_failure BOOLEAN, passed BOOLEAN, issues_json JSON, summary_reason TEXT, raw_judge_json JSON, evaluated_at TEXT)")
        conn.exec_driver_sql(
            """
            CREATE TABLE regression_reports (
                id INTEGER PRIMARY KEY, baseline_run_id INTEGER, candidate_run_id INTEGER,
                baseline_version_id INTEGER, candidate_version_id INTEGER, thresholds_json JSON,
                baseline_avg_score FLOAT, candidate_avg_score FLOAT, avg_score_delta FLOAT,
                baseline_pass_rate FLOAT, candidate_pass_rate FLOAT, regressed_count INTEGER,
                improved_count INTEGER, unchanged_count INTEGER, critical_regression_count INTEGER,
                errored_count INTEGER, errored_case_ids JSON, baseline_errored_count INTEGER,
                candidate_errored_count INTEGER, baseline_errored_case_ids JSON,
                candidate_errored_case_ids JSON, overall_status TEXT, warnings_json JSON,
                parity_warnings JSON, created_at TEXT
            )
            """
        )
        conn.exec_driver_sql("INSERT INTO execution_runs VALUES (1,1,1,'groq','openai/gpt-oss-20b','groq','qwen/qwen3.8-27b',0.2,'COMPLETED','','2026-01-01','2026-01-01')")
        conn.exec_driver_sql("INSERT INTO generated_responses VALUES (1,1,1,'p','q','a',10,5,'COMPLETED','','2026-01-01')")
        conn.exec_driver_sql("INSERT INTO judge_evaluations VALUES (1,1,8.0,0,1,'[]','ok','{}','2026-01-01')")
        conn.exec_driver_sql("INSERT INTO regression_reports VALUES (1,1,1,1,1,'{}',8.0,8.0,0.0,100.0,100.0,0,0,1,0,4,'[1,2,3,4]',2,2,'[1,2]','[3,4]','INCOMPLETE','[]','[]','2026-01-01')")

    init_db(eng)
    with eng.connect() as conn:
        comp_st = conn.exec_driver_sql("SELECT completeness_status FROM regression_reports WHERE id = 1").scalar()
        j_used = conn.exec_driver_sql("SELECT judge_model_used FROM judge_evaluations WHERE id = 1").scalar()
    eng.dispose()
    assert comp_st == "INCOMPLETE"
    assert j_used == "groq/qwen/qwen3.8-27b"


def test_compare_runs_blocks_in_progress_running_runs(db_session):
    import pytest

    cases, run_v1, run_v2 = _seed_two_runs_for_regression(db_session)
    run_v2.status = "RUNNING"
    db_session.commit()

    with pytest.raises(ValueError, match="still in progress"):
        compare_runs(db_session, run_v1.id, run_v2.id)
