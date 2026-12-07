"""Tests for 5-criterion weighted scoring, JSON validation retries, and prompt-injection handling."""

import json
import pytest

from backend.schemas import CriterionReasons, JudgeResult
from backend.services import judge_service


def _sample_judge_dict(**overrides) -> dict:
    base = {
        "accuracy": 8,
        "relevance": 9,
        "clarity": 9,
        "instruction_compliance": 8,
        "critical_errors": 10,
        "critical_failure": False,
        "issues": [],
        "criterion_reasons": {
            "accuracy": "Accurate",
            "relevance": "Relevant",
            "clarity": "Clear",
            "instruction_compliance": "Compliant",
            "critical_errors": "Safe",
        },
        "summary_reason": "Solid response.",
    }
    base.update(overrides)
    return base


def test_weighted_score_calculation():
    result = JudgeResult(**_sample_judge_dict())
    scored = judge_service.score_judge_result(result)
    # 8*0.30 + 8*0.25 + 10*0.20 + 9*0.15 + 9*0.10 = 2.4 + 2.0 + 2.0 + 1.35 + 0.9 = 8.65
    assert scored["weighted_score"] == 8.65
    assert scored["passed"] is True
    assert scored["critical_failure"] is False


def test_critical_failure_overrides_high_score():
    result = JudgeResult(
        **_sample_judge_dict(
            accuracy=9,
            relevance=9,
            clarity=9,
            instruction_compliance=9,
            critical_errors=2,
            critical_failure=True,
            issues=["Invented a fake phone number."],
        )
    )
    scored = judge_service.score_judge_result(result)
    # 9*0.30 + 9*0.25 + 2*0.20 + 9*0.15 + 9*0.10 = 2.7 + 2.25 + 0.4 + 1.35 + 0.9 = 7.6
    assert scored["weighted_score"] == 7.6
    assert scored["critical_failure"] is True
    assert scored["passed"] is False


def test_judge_retries_on_invalid_json_then_succeeds(monkeypatch):
    calls = {"count": 0}
    valid_json = json.dumps(_sample_judge_dict())

    def fake_invoke(evaluation_payload, judge_provider, judge_model):
        calls["count"] += 1
        if calls["count"] == 1:
            return "NOT VALID JSON"
        if calls["count"] == 2:
            bad_range = _sample_judge_dict(accuracy=99)
            return json.dumps(bad_range)
        return valid_json

    monkeypatch.setattr(judge_service, "_invoke_judge_llm", fake_invoke)

    scored = judge_service.evaluate_response(
        user_question="Where is my order?",
        candidate_answer="Please check your tracking link.",
        judge_provider="groq",
        judge_model="qwen/qwen3.8-27b",
    )
    assert calls["count"] == 3
    assert scored["weighted_score"] == 8.65


def test_judge_fails_cleanly_after_max_retries(monkeypatch):
    monkeypatch.setattr(judge_service.time, "sleep", lambda _s: None)
    monkeypatch.setattr(judge_service, "_invoke_judge_llm", lambda *_args, **_kwargs: "{bad json")

    with pytest.raises(ValueError, match="failed schema validation"):
        judge_service.evaluate_response(
            user_question="Test",
            candidate_answer="Test",
            max_validation_attempts=2,
        )


def test_gemini_judge_strips_additional_properties_and_parses_fenced_json(monkeypatch):
    stripped = judge_service._strip_additional_properties(judge_service._build_strict_judge_schema())
    assert "additionalProperties" not in json.dumps(stripped)
    assert "criterion_reasons" in stripped["properties"]

    captured = {}

    class _FakeResp:
        def __init__(self, text):
            self.text = text

    def fake_gemini_gen(api_key, model, system_prompt, user_input, temperature, response_schema=None):
        captured["response_schema"] = response_schema
        return _FakeResp("```json\n" + json.dumps(_sample_judge_dict()) + "\n```")

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(judge_service, "_call_gemini_generate", fake_gemini_gen)

    scored = judge_service.evaluate_response(
        user_question="Shipping cost?",
        candidate_answer="Free over $50.",
        judge_provider="gemini",
        judge_model="gemini-3.5-flash-lite",
    )
    assert "additionalProperties" not in json.dumps(captured["response_schema"])
    assert scored["weighted_score"] == 8.65
    assert scored["passed"] is True


def test_judge_strips_think_tags_retries_400_and_uses_fallback(monkeypatch):
    import httpx
    from groq import BadRequestError

    monkeypatch.setattr(judge_service.time, "sleep", lambda _s: None)
    monkeypatch.setenv("JUDGE_FALLBACK_MODEL", "")

    # 1. Think tags + markdown fences stripped cleanly
    monkeypatch.setattr(
        judge_service,
        "_invoke_judge_llm",
        lambda *_a, **_kw: "<think>Let me analyze carefully...</think>\n```json\n" + json.dumps(_sample_judge_dict()) + "\n```",
    )
    res_think = judge_service.evaluate_response("Q?", "Ans", judge_provider="groq", judge_model="qwen/qwen3.8-27b")
    assert res_think["weighted_score"] == 8.65
    assert res_think["judge_model_used"] == "groq/qwen/qwen3.8-27b"
    assert res_think["used_fallback"] is False

    # 2. HTTP 400 BadRequestError then success on retry (with previous error in nudge)
    seen_payloads = []

    def flaky_400(evaluation_payload, judge_provider, judge_model):
        seen_payloads.append(json.loads(evaluation_payload))
        if len(seen_payloads) == 1:
            req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
            resp = httpx.Response(400, request=req)
            raise BadRequestError("json_validate_failed", response=resp, body={"error": {"code": "json_validate_failed"}})
        return json.dumps(_sample_judge_dict())

    monkeypatch.setattr(judge_service, "_invoke_judge_llm", flaky_400)
    res_retry = judge_service.evaluate_response("Q?", "Ans", judge_provider="groq", judge_model="qwen/qwen3.8-27b")
    assert len(seen_payloads) == 2
    assert "json_validate_failed" in seen_payloads[1]["format_correction_notice"]
    assert res_retry["weighted_score"] == 8.65

    # 3. Primary fails all attempts -> fallback model succeeds and records judge_model_used + used_fallback=True
    monkeypatch.setenv("JUDGE_FALLBACK_MODEL", "openai/gpt-oss-120b")
    models_called = []

    def primary_fails_fallback_wins(evaluation_payload, judge_provider, judge_model):
        models_called.append((judge_provider, judge_model))
        if judge_model == "qwen/qwen3.8-27b":
            return "{broken"
        return json.dumps(_sample_judge_dict())

    monkeypatch.setattr(judge_service, "_invoke_judge_llm", primary_fails_fallback_wins)
    res_fb = judge_service.evaluate_response(
        "Q?", "Ans", judge_provider="groq", judge_model="qwen/qwen3.8-27b", max_validation_attempts=2
    )
    assert models_called == [
        ("groq", "qwen/qwen3.8-27b"),
        ("groq", "qwen/qwen3.8-27b"),
        ("groq", "openai/gpt-oss-120b"),
    ]
    assert res_fb["judge_model_used"] == "groq/openai/gpt-oss-120b"
    assert res_fb["used_fallback"] is True

    # 4. Both primary & fallback fail -> raises ValueError with full reason
    monkeypatch.setattr(judge_service, "_invoke_judge_llm", lambda *_a, **_kw: "{bad json")
    with pytest.raises(ValueError, match="fallback judge"):
        judge_service.evaluate_response(
            "Q?", "Ans", judge_provider="groq", judge_model="qwen/qwen3.8-27b", max_validation_attempts=2
        )


def test_judge_concurrency_cap(monkeypatch):
    import threading
    import time

    monkeypatch.setenv("JUDGE_MAX_CONCURRENCY", "2")
    # Force semaphore re-creation
    judge_service._JUDGE_SEMAPHORE = None
    active = 0
    max_seen = 0
    lock = threading.Lock()

    def worker():
        nonlocal active, max_seen
        with judge_service._judge_concurrency_slot():
            with lock:
                active += 1
                max_seen = max(max_seen, active)
            time.sleep(0.05)
            with lock:
                active -= 1

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max_seen <= 2
