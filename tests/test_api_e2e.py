"""End-to-end FastAPI workflow and resilience tests using mocked LLM responses."""

import json

from backend.services import executor, judge_service
from backend.services.llm_client import LLMCompletion


def test_full_end_to_end_api_workflow(client, monkeypatch):
    # 1. Create prompt v1 and v2
    p_resp = client.post(
        "/api/v1/prompts",
        json={
            "name": "E2E Support Prompt",
            "description": "E2E prompt",
            "initial_content": "Answer politely.",
            "change_note": "v1",
        },
    )
    assert p_resp.status_code == 201
    prompt_data = p_resp.json()
    prompt_id = prompt_data["id"]
    v1_id = prompt_data["versions"][0]["id"]

    v2_resp = client.post(
        f"/api/v1/prompts/{prompt_id}/versions",
        json={"content": "Answer politely. Never invent policies.", "change_note": "v2"},
    )
    assert v2_resp.status_code == 201
    v2_id = v2_resp.json()["id"]

    diff_resp = client.get(f"/api/v1/prompts/{prompt_id}/diff", params={"v1": v1_id, "v2": v2_id})
    assert diff_resp.status_code == 200
    assert diff_resp.json()["added_lines"] >= 1

    # 2. Create collection & import 2 test cases
    col_resp = client.post("/api/v1/collections", json={"name": "E2E Suite", "description": "Suite"})
    assert col_resp.status_code == 201
    col_id = col_resp.json()["id"]

    imp_resp = client.post(
        f"/api/v1/collections/{col_id}/import",
        json={
            "cases": [
                {"title": "Case A", "input_query": "Refund policy?", "reference_context": "No guarantees."},
                {"title": "Case B", "input_query": "Warranty steps?", "reference_context": "1-year warranty."},
            ]
        },
    )
    assert imp_resp.status_code == 201
    assert len(imp_resp.json()) == 2

    # 3. Mock LLM generation & Judge evaluation
    def fake_generate(system_prompt, user_input, provider=None, model=None, temperature=0.2):
        tag = "v2" if "Never invent" in system_prompt else "v1"
        return LLMCompletion(
            text=f"[{tag}] response for {user_input}",
            latency_ms=120,
            token_count=40,
            provider="groq",
            model="openai/gpt-oss-20b",
        )

    def fake_judge(evaluation_payload, judge_provider, judge_model):
        data = json.loads(evaluation_payload)
        ans = data["candidate_answer"]
        if "[v1]" in ans and "Refund" in ans:
            payload = {
                "accuracy": 3, "relevance": 8, "clarity": 8, "instruction_compliance": 3, "critical_errors": 2,
                "critical_failure": True, "issues": ["Guaranteed refund"],
                "criterion_reasons": {k: "test" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": "Failed policy check",
            }
        elif "[v2]" in ans and "Warranty" in ans:
            payload = {
                "accuracy": 7, "relevance": 7, "clarity": 5, "instruction_compliance": 5, "critical_errors": 9,
                "critical_failure": False, "issues": ["Missing warranty steps"],
                "criterion_reasons": {k: "test" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": "Too brief on warranty",
            }
        else:
            payload = {
                "accuracy": 9, "relevance": 9, "clarity": 9, "instruction_compliance": 9, "critical_errors": 10,
                "critical_failure": False, "issues": [],
                "criterion_reasons": {k: "test" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": "Good response",
            }
        return json.dumps(payload)

    monkeypatch.setattr(executor, "generate_completion", fake_generate)
    monkeypatch.setattr(judge_service, "_invoke_judge_llm", fake_judge)

    run1 = client.post("/api/v1/runs", json={"prompt_version_id": v1_id, "collection_id": col_id}).json()
    run2 = client.post("/api/v1/runs", json={"prompt_version_id": v2_id, "collection_id": col_id}).json()
    assert run1["status"] == "COMPLETED"
    assert run2["status"] == "COMPLETED"

    # 4. Run regression comparison & export
    cmp_resp = client.post(
        "/api/v1/regressions/compare",
        json={"baseline_run_id": run1["id"], "candidate_run_id": run2["id"]},
    )
    assert cmp_resp.status_code == 201
    report = cmp_resp.json()
    assert report["improved_count"] == 1
    assert report["regressed_count"] == 1
    assert report["overall_status"] == "FAIL (REGRESSION)"

    export_json = client.get(f"/api/v1/regressions/{report['id']}/export", params={"format": "json"})
    export_csv = client.get(f"/api/v1/regressions/{report['id']}/export", params={"format": "csv"})
    assert export_json.status_code == 200
    assert export_csv.status_code == 200
    assert "Case B" in export_csv.text
    assert "baseline_judge_model_used" in export_csv.text
    export_payload = export_json.json()
    assert export_payload["case_results"][0]["baseline_judge_model_used"] == "groq/qwen/qwen3.8-27b"


def test_partial_batch_failure_isolation(client, monkeypatch):
    p = client.post(
        "/api/v1/prompts",
        json={"name": "Resilience Prompt", "initial_content": "Help user."},
    ).json()
    v1_id = p["versions"][0]["id"]
    col = client.post("/api/v1/collections", json={"name": "Resilience Suite"}).json()
    client.post(
        f"/api/v1/collections/{col['id']}/import",
        json={
            "cases": [
                {"title": "Case 1", "input_query": "FAIL_THIS"},
                {"title": "Case 2", "input_query": "OK_THIS"},
            ]
        },
    )

    def flaky_generate(system_prompt, user_input, provider=None, model=None, temperature=0.2):
        if user_input == "FAIL_THIS":
            raise RuntimeError("Simulated 429 exhaustion")
        return LLMCompletion(text="Valid reply", latency_ms=50, token_count=10, provider="groq", model="m")

    monkeypatch.setattr(executor, "generate_completion", flaky_generate)
    monkeypatch.setattr(
        judge_service,
        "_invoke_judge_llm",
        lambda *_a, **_kw: json.dumps(
            {
                "accuracy": 9, "relevance": 9, "clarity": 9, "instruction_compliance": 9, "critical_errors": 10,
                "critical_failure": False, "issues": [],
                "criterion_reasons": {k: "ok" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": "ok",
            }
        ),
    )

    run = client.post("/api/v1/runs", json={"prompt_version_id": v1_id, "collection_id": col["id"]}).json()
    assert run["status"] == "COMPLETED_WITH_ERRORS"
    statuses = {r["test_input_snapshot"]: r["status"] for r in run["responses"]}
    assert statuses["FAIL_THIS"] == "GENERATION_ERROR"
    assert statuses["OK_THIS"] == "COMPLETED"


def test_compare_runs_blocks_different_collections_with_422_and_flags_incomplete_errored_candidate(client, monkeypatch):
    p = client.post("/api/v1/prompts", json={"name": "Parity Prompt", "initial_content": "Help."}).json()
    v1_id = p["versions"][0]["id"]
    v2_id = client.post(f"/api/v1/prompts/{p['id']}/versions", json={"content": "Help well."}).json()["id"]

    col1 = client.post("/api/v1/collections", json={"name": "Parity Suite 1"}).json()
    col2 = client.post("/api/v1/collections", json={"name": "Parity Suite 2"}).json()
    client.post(f"/api/v1/collections/{col1['id']}/import", json={"cases": [{"title": "C1", "input_query": "Q1"}, {"title": "C2", "input_query": "FAIL_Q2"}]})
    client.post(f"/api/v1/collections/{col2['id']}/import", json={"cases": [{"title": "Other", "input_query": "Q3"}]})

    def fake_gen(system_prompt, user_input, provider=None, model=None, temperature=0.2):
        if "Help well" in system_prompt and user_input == "FAIL_Q2":
            raise RuntimeError("Upstream error")
        return LLMCompletion(text="ok", latency_ms=20, token_count=10, provider="groq", model="m")

    monkeypatch.setattr(executor, "generate_completion", fake_gen)
    monkeypatch.setattr(
        judge_service,
        "_invoke_judge_llm",
        lambda *_a, **_kw: json.dumps(
            {
                "accuracy": 9, "relevance": 9, "clarity": 9, "instruction_compliance": 9, "critical_errors": 10,
                "critical_failure": False, "issues": [],
                "criterion_reasons": {k: "ok" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": "ok",
            }
        ),
    )

    run_c1_v1 = client.post("/api/v1/runs", json={"prompt_version_id": v1_id, "collection_id": col1["id"], "temperature": 0.2}).json()
    run_c1_v2 = client.post("/api/v1/runs", json={"prompt_version_id": v2_id, "collection_id": col1["id"], "temperature": 0.6}).json()
    run_c2_v1 = client.post("/api/v1/runs", json={"prompt_version_id": v1_id, "collection_id": col2["id"]}).json()

    mismatch = client.post(
        "/api/v1/regressions/compare",
        json={"baseline_run_id": run_c1_v1["id"], "candidate_run_id": run_c2_v1["id"]},
    )
    assert mismatch.status_code == 422

    cmp_resp = client.post(
        "/api/v1/regressions/compare",
        json={"baseline_run_id": run_c1_v1["id"], "candidate_run_id": run_c1_v2["id"]},
    )
    assert cmp_resp.status_code == 201
    report = cmp_resp.json()
    assert report["overall_status"] == "INCOMPLETE"
    assert report["errored_count"] == 1
    assert len(report["errored_case_ids"]) == 1
    assert len(report["parity_warnings"]) == 1
    assert "temperature" in report["parity_warnings"][0].lower()


def test_async_run_crash_recovery_reconcile_and_wal_mode(client, db_session, tmp_path, monkeypatch):
    from backend.database import _build_engine
    from backend.models import ExecutionRun, GeneratedResponse
    from backend.services.executor import execute_run_background, reconcile_interrupted_runs
    from frontend.api_client import BackendClient

    # Verify BackendClient uses sensible 30s default timeout
    bc = BackendClient()
    assert bc.timeout == 30.0

    # Verify SQLite WAL mode and busy_timeout on file-backed engine
    wal_db = tmp_path / "wal_check.sqlite"
    wal_eng = _build_engine(f"sqlite:///{wal_db.as_posix()}")
    with wal_eng.connect() as conn:
        mode = conn.exec_driver_sql("PRAGMA journal_mode").scalar()
        busy = conn.exec_driver_sql("PRAGMA busy_timeout").scalar()
    wal_eng.dispose()
    assert str(mode).lower() == "wal"
    assert int(busy) == 5000

    # Create prompt + collection
    p = client.post("/api/v1/prompts", json={"name": "Async Prompt", "initial_content": "Help."}).json()
    v1_id = p["versions"][0]["id"]
    col = client.post("/api/v1/collections", json={"name": "Async Suite"}).json()
    tc = client.post(f"/api/v1/collections/{col['id']}/cases", json={"title": "C1", "input_query": "Hi"}).json()

    # 1. Background crash inside execute_run_sync marks run FAILED instead of leaving RUNNING
    run_row = ExecutionRun(
        prompt_version_id=v1_id,
        collection_id=col["id"],
        generator_provider="groq",
        generator_model="openai/gpt-oss-20b",
        judge_provider="groq",
        judge_model="qwen/qwen3.8-27b",
        status="RUNNING",
    )
    db_session.add(run_row)
    db_session.commit()
    db_session.refresh(run_row)

    class _NoCloseSession:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, item):
            return getattr(self._inner, item)

        def close(self):
            pass

    monkeypatch.setattr(executor, "SessionLocal", lambda: _NoCloseSession(db_session))
    monkeypatch.setattr(executor, "execute_run_sync", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Simulated worker crash")))

    execute_run_background(run_row.id)
    db_session.expire_all()
    crashed_run = db_session.query(ExecutionRun).filter(ExecutionRun.id == run_row.id).first()
    assert crashed_run.status == "FAILED"
    assert "Simulated worker crash" in crashed_run.error_summary
    assert crashed_run.completed_at is not None

    # 2. Server restart reconciliation marks leftover RUNNING runs & responses as FAILED
    killed_run = ExecutionRun(
        prompt_version_id=v1_id,
        collection_id=col["id"],
        generator_provider="groq",
        generator_model="openai/gpt-oss-20b",
        judge_provider="groq",
        judge_model="qwen/qwen3.8-27b",
        status="RUNNING",
    )
    db_session.add(killed_run)
    db_session.flush()
    stale_resp = GeneratedResponse(
        run_id=killed_run.id,
        test_case_id=tc["id"],
        prompt_snapshot="Help.",
        test_input_snapshot="Hi",
        status="RUNNING",
    )
    db_session.add(stale_resp)
    db_session.commit()

    reconciled = reconcile_interrupted_runs(db_session)
    assert reconciled == 1
    db_session.expire_all()
    recovered = db_session.query(ExecutionRun).filter(ExecutionRun.id == killed_run.id).first()
    assert recovered.status == "FAILED"
    assert recovered.completed_at is not None
    assert recovered.responses[0].status == "GENERATION_ERROR"


def test_run_and_evaluate_ui_async_polling(monkeypatch):
    import time
    from streamlit.testing.v1 import AppTest
    from frontend.api_client import BackendClient

    captured_payloads = []
    poll_calls = {"count": 0}
    sleep_calls = []

    monkeypatch.setattr(
        BackendClient,
        "list_prompts",
        lambda self, search=None: [
            {"id": 1, "name": "Demo", "versions": [{"id": 10, "version_number": 1, "change_note": "v1"}]}
        ],
    )
    monkeypatch.setattr(
        BackendClient,
        "list_collections",
        lambda self: [
            {
                "id": 1,
                "name": "Suite",
                "test_cases": [
                    {"id": 101, "is_active": True},
                    {"id": 102, "is_active": True},
                ],
            }
        ],
    )
    monkeypatch.setattr(
        BackendClient,
        "list_runs",
        lambda self: [
            {
                "id": 5,
                "prompt_version_id": 10,
                "collection_id": 1,
                "generator_provider": "groq",
                "generator_model": "openai/gpt-oss-20b",
                "judge_provider": "groq",
                "judge_model": "qwen/qwen3.8-27b",
                "temperature": 0.2,
                "status": "COMPLETED",
                "started_at": "2026-12-06T00:00:00Z",
                "completed_at": "2026-12-06T00:00:10Z",
                "prompt_name": "Demo",
                "version_number": 1,
                "collection_name": "Suite",
                "avg_weighted_score": 8.5,
                "pass_rate": 100.0,
                "total_cases": 2,
                "completed_cases": 2,
            }
        ],
    )

    def fake_create_run(self, payload):
        captured_payloads.append(payload)
        return {"id": 5, "collection_id": 1, "status": "RUNNING", "responses": []}

    def fake_get_run(self, run_id):
        base_meta = {
            "id": run_id,
            "collection_id": 1,
            "generator_provider": "groq",
            "generator_model": "openai/gpt-oss-20b",
            "judge_provider": "groq",
            "judge_model": "qwen/qwen3.8-27b",
            "temperature": 0.2,
            "include_reference_context": False,
            "error_summary": "",
        }
        if not captured_payloads:
            return {**base_meta, "status": "COMPLETED", "responses": []}
        poll_calls["count"] += 1
        if poll_calls["count"] == 1:
            return {
                **base_meta,
                "status": "RUNNING",
                "responses": [
                    {
                        "test_case_id": 101,
                        "test_input_snapshot": "Q1",
                        "status": "COMPLETED",
                        "latency_ms": 100,
                        "response_text": "A1",
                        "error_message": "",
                        "evaluation": {
                            "weighted_score": 8.5,
                            "critical_failure": False,
                            "passed": True,
                            "issues_json": [],
                            "summary_reason": "Good",
                            "criterion_scores": [],
                        },
                    }
                ],
            }
        return {
            **base_meta,
            "status": "COMPLETED",
            "responses": [
                {
                    "test_case_id": 101,
                    "test_input_snapshot": "Q1",
                    "status": "COMPLETED",
                    "latency_ms": 100,
                    "response_text": "A1",
                    "error_message": "",
                    "evaluation": {
                        "weighted_score": 8.5,
                        "critical_failure": False,
                        "passed": True,
                        "issues_json": [],
                        "summary_reason": "Good",
                        "criterion_scores": [],
                    },
                },
                {
                    "test_case_id": 102,
                    "test_input_snapshot": "Q2",
                    "status": "COMPLETED",
                    "latency_ms": 120,
                    "response_text": "A2",
                    "error_message": "",
                    "evaluation": {
                        "weighted_score": 8.5,
                        "critical_failure": False,
                        "passed": True,
                        "issues_json": [],
                        "summary_reason": "Good",
                        "criterion_scores": [],
                    },
                },
            ],
        }

    orig_sleep = time.sleep

    def fake_sleep(secs):
        if secs >= 1.0:
            sleep_calls.append(secs)
        else:
            orig_sleep(secs)

    monkeypatch.setattr(BackendClient, "create_run", fake_create_run)
    monkeypatch.setattr(BackendClient, "get_run", fake_get_run)
    monkeypatch.setattr(time, "sleep", fake_sleep)

    from pathlib import Path
    page_path = Path(__file__).resolve().parent.parent / "frontend" / "pages" / "3_Run_and_Evaluate.py"
    at = AppTest.from_file(str(page_path), default_timeout=30)
    at.run()
    assert not at.exception

    btn = [b for b in at.button if b.label == "Execute & Judge Batch Run"][0]
    btn.click().run()
    assert not at.exception
    assert len(captured_payloads) == 1
    assert captured_payloads[0]["run_async"] is True
    assert poll_calls["count"] >= 2
    assert sleep_calls == [3.0]


def test_reference_context_grounding_cors_whitespace_csv_sanitization_and_versionless_ui(client, monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from frontend.api_client import BackendClient

    # 1. CORS allowlist check
    cors_allowed = client.get("/health", headers={"Origin": "http://localhost:8501"})
    assert cors_allowed.headers.get("access-control-allow-origin") == "http://localhost:8501"
    assert cors_allowed.headers.get("access-control-allow-credentials") == "true"

    cors_blocked = client.get("/health", headers={"Origin": "https://evil-attacker.example"})
    assert "access-control-allow-origin" not in cors_blocked.headers

    # 2. Whitespace stripping before min_length validation
    assert client.post("/api/v1/prompts", json={"name": "   ", "initial_content": "ok"}).status_code == 422
    assert client.post("/api/v1/prompts", json={"name": "Valid", "initial_content": "   "}).status_code == 422
    assert client.post("/api/v1/collections", json={"name": "   "}).status_code == 422

    # 3. Reference context template passed identically to generator when enabled
    p = client.post("/api/v1/prompts", json={"name": "Ctx Prompt", "initial_content": "Follow context."}).json()
    v1_id = p["versions"][0]["id"]
    col = client.post("/api/v1/collections", json={"name": "Ctx Suite"}).json()
    client.post(
        f"/api/v1/collections/{col['id']}/cases",
        json={
            "title": "=HYPERLINK(\"http://bad\")",
            "input_query": "Shipping time?",
            "reference_context": "Standard shipping is 5-7 business days.",
        },
    )

    seen_inputs = []

    def fake_gen(system_prompt, user_input, provider=None, model=None, temperature=0.2):
        seen_inputs.append(user_input)
        return LLMCompletion(text="5-7 business days.", latency_ms=20, token_count=10, provider="groq", model="m")

    monkeypatch.setattr(executor, "generate_completion", fake_gen)
    monkeypatch.setattr(
        judge_service,
        "_invoke_judge_llm",
        lambda *_a, **_kw: json.dumps(
            {
                "accuracy": 9, "relevance": 9, "clarity": 9, "instruction_compliance": 9, "critical_errors": 10,
                "critical_failure": False, "issues": [],
                "criterion_reasons": {k: "ok" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": "ok",
            }
        ),
    )

    run_grounded = client.post("/api/v1/runs", json={"prompt_version_id": v1_id, "collection_id": col["id"]}).json()
    assert run_grounded["include_reference_context"] is True
    assert seen_inputs[0] == "Context:\nStandard shipping is 5-7 business days.\n\nCustomer query:\nShipping time?"

    run_ungrounded = client.post(
        "/api/v1/runs",
        json={"prompt_version_id": v1_id, "collection_id": col["id"], "include_reference_context": False},
    ).json()
    assert run_ungrounded["include_reference_context"] is False
    assert seen_inputs[1] == "Shipping time?"

    # 4. CSV export neutralizes leading = + - @ cells
    rep = client.post(
        "/api/v1/regressions/compare",
        json={"baseline_run_id": run_grounded["id"], "candidate_run_id": run_ungrounded["id"]},
    ).json()
    assert any("include_reference_context" in w for w in rep["parity_warnings"])
    csv_resp = client.get(f"/api/v1/regressions/{rep['id']}/export", params={"format": "csv"})
    assert csv_resp.status_code == 200
    assert "'=HYPERLINK" in csv_resp.text

    # 5. Versionless prompt guard in 3_Run_and_Evaluate.py
    monkeypatch.setattr(
        BackendClient,
        "list_prompts",
        lambda self, search=None: [{"id": 1, "name": "EmptyPrompt", "versions": []}],
    )
    monkeypatch.setattr(
        BackendClient,
        "list_collections",
        lambda self: [{"id": 1, "name": "Suite", "test_cases": [{"id": 1, "is_active": True, "reference_context": ""}]}],
    )
    monkeypatch.setattr(BackendClient, "list_runs", lambda self: [])
    page_path = Path(__file__).resolve().parent.parent / "frontend" / "pages" / "3_Run_and_Evaluate.py"
    at = AppTest.from_file(str(page_path), default_timeout=30)
    at.run()
    assert not at.exception
    run_btn = [b for b in at.button if b.label == "Execute & Judge Batch Run"][0]
    assert run_btn.disabled is True


def test_rejudge_errors_only_touches_errored_and_preserves_successful_evals(client, monkeypatch):
    p = client.post("/api/v1/prompts", json={"name": "Rejudge Prompt", "initial_content": "Help."}).json()
    v1_id = p["versions"][0]["id"]
    col = client.post("/api/v1/collections", json={"name": "Rejudge Suite"}).json()
    client.post(
        f"/api/v1/collections/{col['id']}/import",
        json={
            "cases": [
                {"title": "Case OK", "input_query": "Q_OK"},
                {"title": "Case JudgeErr", "input_query": "Q_ERR"},
            ]
        },
    )

    gen_calls = []

    def fake_gen(system_prompt, user_input, provider=None, model=None, temperature=0.2):
        gen_calls.append(user_input)
        return LLMCompletion(text=f"Reply:{user_input}", latency_ms=10, token_count=5, provider="groq", model="m")

    judge_calls = []
    fail_err_case = {"flag": True}

    def fake_judge(evaluation_payload, judge_provider, judge_model):
        data = json.loads(evaluation_payload)
        judge_calls.append(data["user_question"])
        if fail_err_case["flag"] and data["user_question"] == "Q_ERR":
            return "{broken"
        score = 8 if data["user_question"] == "Q_OK" else 9
        return json.dumps(
            {
                "accuracy": score, "relevance": score, "clarity": score, "instruction_compliance": score, "critical_errors": 10,
                "critical_failure": False, "issues": [],
                "criterion_reasons": {k: "ok" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": f"Scored {score}",
            }
        )

    monkeypatch.setattr(executor, "generate_completion", fake_gen)
    monkeypatch.setattr(judge_service, "_invoke_judge_llm", fake_judge)
    monkeypatch.setattr(judge_service.time, "sleep", lambda _s: None)

    run = client.post("/api/v1/runs", json={"prompt_version_id": v1_id, "collection_id": col["id"]}).json()
    assert run["status"] == "COMPLETED_WITH_ERRORS"
    assert len(gen_calls) == 2

    ok_resp = [r for r in run["responses"] if r["test_input_snapshot"] == "Q_OK"][0]
    err_resp = [r for r in run["responses"] if r["test_input_snapshot"] == "Q_ERR"][0]
    assert ok_resp["status"] == "COMPLETED"
    assert err_resp["status"] == "JUDGE_ERROR"
    orig_ok_eval_id = ok_resp["evaluation"]["id"]

    # Calling POST /evaluations/judge on successful response must NOT invoke judge or alter evaluation
    judge_calls.clear()
    untouched = client.post("/api/v1/evaluations/judge", json={"response_id": ok_resp["id"]})
    assert untouched.status_code == 200
    assert untouched.json()["id"] == orig_ok_eval_id
    assert judge_calls == []

    # Now judge recovers; call POST /runs/{id}/rejudge-errors
    fail_err_case["flag"] = False
    gen_calls.clear()
    judge_calls.clear()
    rejudged = client.post(f"/api/v1/runs/{run['id']}/rejudge-errors")
    assert rejudged.status_code == 200
    rejudged_data = rejudged.json()

    # Must NOT regenerate responses and must ONLY judge Q_ERR
    assert gen_calls == []
    assert judge_calls == ["Q_ERR"]
    assert rejudged_data["status"] == "COMPLETED"
    ok_after = [r for r in rejudged_data["responses"] if r["test_input_snapshot"] == "Q_OK"][0]
    err_after = [r for r in rejudged_data["responses"] if r["test_input_snapshot"] == "Q_ERR"][0]
    assert ok_after["evaluation"]["id"] == orig_ok_eval_id
    assert err_after["status"] == "COMPLETED"
    assert err_after["evaluation"]["weighted_score"] == 9.2


def test_honest_run_summary_and_export_displays_denominators(client, monkeypatch):
    p = client.post("/api/v1/prompts", json={"name": "Honest Prompt", "initial_content": "Help."}).json()
    v1_id = p["versions"][0]["id"]
    v2_id = client.post(f"/api/v1/prompts/{p['id']}/versions", json={"content": "Help carefully."}).json()["id"]
    col = client.post("/api/v1/collections", json={"name": "Honest Suite"}).json()
    client.post(
        f"/api/v1/collections/{col['id']}/import",
        json={"cases": [{"title": "C1", "input_query": "Q1"}, {"title": "C2", "input_query": "Q2"}]},
    )

    monkeypatch.setattr(
        executor,
        "generate_completion",
        lambda *_a, **_kw: LLMCompletion(text="ok", latency_ms=10, token_count=5, provider="groq", model="m"),
    )

    def fake_judge(evaluation_payload, judge_provider, judge_model):
        data = json.loads(evaluation_payload)
        # Fail Q2 in v1 via JUDGE_ERROR; pass everything else
        if data["user_question"] == "Q2" and "Q2" in data["candidate_answer"] or True:
            pass
        return json.dumps(
            {
                "accuracy": 9, "relevance": 9, "clarity": 9, "instruction_compliance": 9, "critical_errors": 10,
                "critical_failure": False, "issues": [],
                "criterion_reasons": {k: "ok" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": "ok",
            }
        )

    # First run: Q2 fails judge -> 1/2 passed (50.0%), 1 not evaluated
    def judge_with_one_error(evaluation_payload, judge_provider, judge_model):
        data = json.loads(evaluation_payload)
        if data["user_question"] == "Q2":
            return "{broken"
        return fake_judge(evaluation_payload, judge_provider, judge_model)

    monkeypatch.setattr(judge_service, "_invoke_judge_llm", judge_with_one_error)
    monkeypatch.setattr(judge_service.time, "sleep", lambda _s: None)
    run1 = client.post("/api/v1/runs", json={"prompt_version_id": v1_id, "collection_id": col["id"]}).json()

    monkeypatch.setattr(judge_service, "_invoke_judge_llm", fake_judge)
    run2 = client.post("/api/v1/runs", json={"prompt_version_id": v2_id, "collection_id": col["id"]}).json()

    summaries = {r["id"]: r for r in client.get("/api/v1/runs").json()}
    s1 = summaries[run1["id"]]
    assert s1["passed_cases"] == 1
    assert s1["total_cases"] == 2
    assert s1["errored_cases"] == 1
    assert s1["pass_rate"] == 50.0
    assert s1["pass_rate_display"] == "1/2 passed (50.0%), 1 not evaluated"
    assert "1/2 evaluated" in s1["avg_score_label"]

    rep = client.post(
        "/api/v1/regressions/compare",
        json={"baseline_run_id": run1["id"], "candidate_run_id": run2["id"]},
    ).json()
    assert rep["completeness_status"] == "INCOMPLETE"
    assert rep["aligned_avg_label"] == "aligned over 1 common evaluated cases"
    assert rep["baseline_pass_rate_display"] == "1/2 passed (50.0%), 1 not evaluated"
    assert rep["candidate_pass_rate_display"] == "2/2 passed (100.0%)"

    csv_text = client.get(f"/api/v1/regressions/{rep['id']}/export", params={"format": "csv"}).text
    assert "INCOMPLETE" in csv_text
    assert "aligned over 1 common evaluated cases" in csv_text
    assert "1/2 passed (50.0%), 1 not evaluated" in csv_text


def test_edit_delete_pagination_and_generator_max_tokens(client, monkeypatch):
    from types import SimpleNamespace
    from backend.services import llm_client

    # 1. Generator max_tokens cap forwarded to both Groq and Gemini
    captured_max = {}

    def fake_groq_chat(api_key, model, messages, temperature, response_format=None, max_tokens=None):
        captured_max["groq"] = max_tokens
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(total_tokens=5),
        )

    def fake_gemini_gen(api_key, model, system_prompt, user_input, temperature, response_schema=None, max_output_tokens=None):
        captured_max["gemini"] = max_output_tokens
        return SimpleNamespace(text="ok", usage_metadata=SimpleNamespace(total_token_count=5))

    monkeypatch.setenv("GENERATOR_MAX_TOKENS", "1024")
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(llm_client, "_call_groq_chat", fake_groq_chat)
    monkeypatch.setattr(llm_client, "_call_gemini_generate", fake_gemini_gen)

    llm_client.generate_completion("sys", "user", provider="groq")
    llm_client.generate_completion("sys", "user", provider="gemini")
    assert captured_max["groq"] == 1024
    assert captured_max["gemini"] == 1024

    # 2. Edit/Delete prompts, collections, and test cases + Pagination
    p1 = client.post("/api/v1/prompts", json={"name": "P1", "description": "d1", "initial_content": "c1"}).json()
    p2 = client.post("/api/v1/prompts", json={"name": "P2", "description": "d2", "initial_content": "c2"}).json()
    p3 = client.post("/api/v1/prompts", json={"name": "P3", "description": "d3", "initial_content": "c3"}).json()

    page1 = client.get("/api/v1/prompts", params={"limit": 2, "offset": 0}).json()
    page2 = client.get("/api/v1/prompts", params={"limit": 2, "offset": 2}).json()
    assert len(page1) == 2
    assert len(page2) == 1

    upd_p = client.patch(f"/api/v1/prompts/{p1['id']}", json={"name": "P1-Edited", "description": "updated"}).json()
    assert upd_p["name"] == "P1-Edited"
    assert upd_p["description"] == "updated"

    col1 = client.post("/api/v1/collections", json={"name": "Col1", "description": "d"}).json()
    col2 = client.post("/api/v1/collections", json={"name": "Col2", "description": "d"}).json()
    assert len(client.get("/api/v1/collections", params={"limit": 1, "offset": 0}).json()) == 1
    assert len(client.get("/api/v1/collections", params={"limit": 1, "offset": 1}).json()) == 1

    upd_c = client.patch(f"/api/v1/collections/{col1['id']}", json={"name": "Col1-Edited"}).json()
    assert upd_c["name"] == "Col1-Edited"

    tc1 = client.post(f"/api/v1/collections/{col1['id']}/cases", json={"title": "T1", "input_query": "Q1"}).json()
    tc2 = client.post(f"/api/v1/collections/{col1['id']}/cases", json={"title": "T2", "input_query": "Q2"}).json()
    upd_tc = client.patch(f"/api/v1/cases/{tc1['id']}", json={"title": "T1-Edited", "tags": ["edited"]}).json()
    assert upd_tc["title"] == "T1-Edited"
    assert upd_tc["tags_json"] == ["edited"]

    # Delete unreferenced test case, collection, and prompt succeed (204)
    assert client.delete(f"/api/v1/cases/{tc2['id']}").status_code == 204
    assert client.delete(f"/api/v1/collections/{col2['id']}").status_code == 204
    assert client.delete(f"/api/v1/prompts/{p3['id']}").status_code == 204

    # Referenced prompt/collection/case blocked with 409 Conflict
    monkeypatch.setattr(executor, "generate_completion", lambda *_a, **_kw: LLMCompletion(text="ok", latency_ms=10, token_count=5, provider="groq", model="m"))
    monkeypatch.setattr(
        judge_service,
        "_invoke_judge_llm",
        lambda *_a, **_kw: json.dumps(
            {
                "accuracy": 9, "relevance": 9, "clarity": 9, "instruction_compliance": 9, "critical_errors": 10,
                "critical_failure": False, "issues": [],
                "criterion_reasons": {k: "ok" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": "ok",
            }
        ),
    )
    run = client.post("/api/v1/runs", json={"prompt_version_id": p1["versions"][0]["id"], "collection_id": col1["id"]})
    assert run.status_code == 201
    assert client.delete(f"/api/v1/prompts/{p1['id']}").status_code == 409
    assert client.delete(f"/api/v1/collections/{col1['id']}").status_code == 409
    assert client.delete(f"/api/v1/cases/{tc1['id']}").status_code == 409

    # Unused p2 still deletable
    assert client.delete(f"/api/v1/prompts/{p2['id']}").status_code == 204


def test_compare_runs_idempotent(client, monkeypatch):
    p = client.post("/api/v1/prompts", json={"name": "Idemp Prompt", "initial_content": "Help."}).json()
    v1_id = p["versions"][0]["id"]
    col = client.post("/api/v1/collections", json={"name": "Idemp Suite"}).json()
    client.post(
        f"/api/v1/collections/{col['id']}/cases",
        json={"title": "Case 1", "input_query": "How do I reset my password?"},
    )

    monkeypatch.setattr(
        executor,
        "generate_completion",
        lambda *_a, **_kw: LLMCompletion(text="Click reset.", latency_ms=10, token_count=5, provider="groq", model="m"),
    )
    monkeypatch.setattr(
        judge_service,
        "_invoke_judge_llm",
        lambda *_a, **_kw: json.dumps(
            {
                "accuracy": 9, "relevance": 9, "clarity": 9, "instruction_compliance": 9, "critical_errors": 10,
                "critical_failure": False, "issues": [],
                "criterion_reasons": {k: "ok" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": "ok",
            }
        ),
    )

    run1 = client.post("/api/v1/runs", json={"prompt_version_id": v1_id, "collection_id": col["id"], "temperature": 0.2}).json()
    run2 = client.post("/api/v1/runs", json={"prompt_version_id": v1_id, "collection_id": col["id"], "temperature": 0.2}).json()

    r1 = client.post("/api/v1/regressions/compare", json={"baseline_run_id": run1["id"], "candidate_run_id": run2["id"]})
    r2 = client.post("/api/v1/regressions/compare", json={"baseline_run_id": run1["id"], "candidate_run_id": run2["id"]})
    assert r1.status_code == 201
    assert r2.status_code == 201
    assert r1.json()["id"] == r2.json()["id"]
    assert len(client.get("/api/v1/regressions").json()) == 1

    r3 = client.post(
        "/api/v1/regressions/compare",
        json={
            "baseline_run_id": run1["id"],
            "candidate_run_id": run2["id"],
            "thresholds": {"min_pass_score": 8.5},
        },
    )
    assert r3.status_code == 201
    assert r3.json()["id"] != r1.json()["id"]
    assert len(client.get("/api/v1/regressions").json()) == 2


def test_temperature_mismatch_parity_warning_in_api_export_and_ui(client, monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from frontend.api_client import BackendClient

    p = client.post("/api/v1/prompts", json={"name": "ShopEase Temp", "initial_content": "Help politely."}).json()
    v1_id = p["versions"][0]["id"]
    col = client.post("/api/v1/collections", json={"name": "Temp Suite"}).json()
    tc = client.post(
        f"/api/v1/collections/{col['id']}/cases",
        json={"title": "Order Status", "input_query": "Where is my order?"},
    ).json()

    monkeypatch.setattr(
        executor,
        "generate_completion",
        lambda *_a, **_kw: LLMCompletion(text="Check orders page.", latency_ms=15, token_count=8, provider="groq", model="m"),
    )
    monkeypatch.setattr(
        judge_service,
        "_invoke_judge_llm",
        lambda *_a, **_kw: json.dumps(
            {
                "accuracy": 8, "relevance": 9, "clarity": 9, "instruction_compliance": 8, "critical_errors": 10,
                "critical_failure": False, "issues": [],
                "criterion_reasons": {k: "ok" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": "Clear answer",
            }
        ),
    )

    run_base = client.post(
        "/api/v1/runs",
        json={"prompt_version_id": v1_id, "collection_id": col["id"], "temperature": 0.2},
    ).json()
    run_cand = client.post(
        "/api/v1/runs",
        json={"prompt_version_id": v1_id, "collection_id": col["id"], "temperature": 0.4},
    ).json()

    cmp_resp = client.post(
        "/api/v1/regressions/compare",
        json={"baseline_run_id": run_base["id"], "candidate_run_id": run_cand["id"]},
    )
    assert cmp_resp.status_code == 201
    report = cmp_resp.json()
    expected_warning = "Generator temperature differs: baseline=0.2 vs candidate=0.4."
    assert expected_warning in report["parity_warnings"]

    export_json = client.get(f"/api/v1/regressions/{report['id']}/export", params={"format": "json"})
    assert export_json.status_code == 200
    assert expected_warning in export_json.json()["parity_warnings"]

    export_csv = client.get(f"/api/v1/regressions/{report['id']}/export", params={"format": "csv"})
    assert export_csv.status_code == 200
    assert "Parity Warnings" in export_csv.text
    assert expected_warning in export_csv.text

    runs_list = client.get("/api/v1/runs").json()
    run_base_detail = client.get(f"/api/v1/runs/{run_base['id']}").json()
    run_cand_detail = client.get(f"/api/v1/runs/{run_cand['id']}").json()

    monkeypatch.setattr(BackendClient, "list_runs", lambda self: runs_list)
    monkeypatch.setattr(BackendClient, "list_regressions", lambda self: [report])
    monkeypatch.setattr(
        BackendClient,
        "get_run",
        lambda self, rid: run_base_detail if rid == run_base["id"] else run_cand_detail,
    )
    monkeypatch.setattr(
        BackendClient,
        "export_regression_raw",
        lambda self, rep_id, fmt: export_json.content if fmt == "json" else export_csv.content,
    )

    page_path = Path(__file__).resolve().parent.parent / "frontend" / "pages" / "4_Regression_Analysis.py"
    at = AppTest.from_file(str(page_path), default_timeout=30)
    at.run()
    assert not at.exception
    warning_texts = [w.value for w in at.warning]
    assert any(expected_warning in txt for txt in warning_texts)
    assert tc["title"] in export_csv.text


def test_regression_gate_cli_exit_codes(client, db_session, monkeypatch, capsys):
    from backend import database
    from scripts import regression_gate

    p = client.post("/api/v1/prompts", json={"name": "Gate Prompt", "initial_content": "Help user."}).json()
    v1_id = p["versions"][0]["id"]
    v2_id = client.post(
        f"/api/v1/prompts/{p['id']}/versions",
        json={"content": "Help user accurately."},
    ).json()["id"]
    col = client.post("/api/v1/collections", json={"name": "Gate Suite"}).json()
    client.post(f"/api/v1/collections/{col['id']}/cases", json={"title": "Gate Case", "input_query": "Refund?"})

    monkeypatch.setattr(
        executor,
        "generate_completion",
        lambda system_prompt, *_a, **_kw: LLMCompletion(
            text="accurate" if "accurately" in system_prompt else "basic",
            latency_ms=10,
            token_count=5,
            provider="groq",
            model="m",
        ),
    )

    def fake_judge(evaluation_payload, *_a, **_kw):
        ans = json.loads(evaluation_payload)["candidate_answer"]
        score = 9 if ans == "accurate" else 5
        return json.dumps(
            {
                "accuracy": score, "relevance": score, "clarity": score, "instruction_compliance": score, "critical_errors": 9,
                "critical_failure": False, "issues": [],
                "criterion_reasons": {k: "ok" for k in ("accuracy", "relevance", "clarity", "instruction_compliance", "critical_errors")},
                "summary_reason": "ok",
            }
        )

    monkeypatch.setattr(judge_service, "_invoke_judge_llm", fake_judge)

    run_low = client.post("/api/v1/runs", json={"prompt_version_id": v1_id, "collection_id": col["id"]}).json()
    run_high = client.post("/api/v1/runs", json={"prompt_version_id": v2_id, "collection_id": col["id"]}).json()

    monkeypatch.setattr(regression_gate, "init_db", lambda: None)
    monkeypatch.setattr(regression_gate, "SessionLocal", lambda: db_session)
    # Prevent db.close() in main() from closing the shared fixture session mid-test
    monkeypatch.setattr(db_session, "close", lambda: None)
    monkeypatch.setattr(database, "SessionLocal", lambda: db_session)

    # Improving run (low -> high) passes gate -> exit 0
    rc_pass = regression_gate.main(["--baseline-run", str(run_low["id"]), "--candidate-run", str(run_high["id"])])
    assert rc_pass == 0
    out_pass = capsys.readouterr().out
    assert "Overall Status : PASS" in out_pass

    # Regressing run (high -> low) fails gate -> exit 1
    rc_fail = regression_gate.main(["--baseline-run", str(run_high["id"]), "--candidate-run", str(run_low["id"])])
    assert rc_fail == 1
    out_fail = capsys.readouterr().out
    assert "FAIL" in out_fail

    # Invalid thresholds JSON -> exit 1
    rc_bad = regression_gate.main(
        ["--baseline-run", str(run_low["id"]), "--candidate-run", str(run_high["id"]), "--thresholds", "{bad"]
    )
    assert rc_bad == 1
