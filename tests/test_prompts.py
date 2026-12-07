"""Tests for prompt creation, immutable versioning, and version diffing."""

from backend.schemas import PromptCreate, PromptVersionCreate
from backend.services.prompt_service import (
    compute_version_diff,
    create_prompt,
    create_prompt_version,
    get_prompt,
)


def test_prompt_version_immutability_and_diff(db_session):
    prompt = create_prompt(
        db_session,
        PromptCreate(
            name="Support Bot",
            description="Test prompt family",
            initial_content="Line 1: Be polite.\nLine 2: Answer clearly.",
            change_note="Initial v1",
        ),
    )
    assert len(prompt.versions) == 1
    v1 = prompt.versions[0]
    assert v1.version_number == 1

    v2 = create_prompt_version(
        db_session,
        prompt.id,
        PromptVersionCreate(
            content="Line 1: Be polite.\nLine 2: Never invent policies.\nLine 3: Answer clearly.",
            change_note="Added policy rule",
        ),
    )
    assert v2.version_number == 2

    reloaded = get_prompt(db_session, prompt.id)
    assert len(reloaded.versions) == 2
    assert reloaded.versions[0].content == "Line 1: Be polite.\nLine 2: Answer clearly."

    diff = compute_version_diff(db_session, prompt.id, v1.id, v2.id)
    assert diff.added_lines >= 1
    assert "+Line 2: Never invent policies." in diff.unified_diff


def test_diff_handles_double_dash_and_double_plus_content_lines(db_session):
    prompt = create_prompt(
        db_session,
        PromptCreate(
            name="Prefix Diff Bot",
            initial_content="Keep polite.\n-- Old rule\nEnd.",
            change_note="v1",
        ),
    )
    v1 = prompt.versions[0]
    v2 = create_prompt_version(
        db_session,
        prompt.id,
        PromptVersionCreate(
            content="Keep polite.\n++ New rule\nEnd.",
            change_note="v2",
        ),
    )

    diff = compute_version_diff(db_session, prompt.id, v1.id, v2.id)
    assert diff.removed_lines == 1
    assert diff.added_lines == 1
    removed = [ln.content for ln in diff.lines if ln.line_type == "removed"]
    added = [ln.content for ln in diff.lines if ln.line_type == "added"]
    assert removed == ["-- Old rule"]
    assert added == ["++ New rule"]


def test_create_prompt_version_retries_on_integrity_error_and_raises_conflict(db_session, monkeypatch):
    import pytest
    from sqlalchemy.exc import IntegrityError
    from backend.services.prompt_service import ConflictError

    prompt = create_prompt(db_session, PromptCreate(name="Race Bot", initial_content="v1"))
    orig_commit = db_session.commit
    calls = {"n": 0}

    def commit_once_fail():
        calls["n"] += 1
        if calls["n"] == 1:
            raise IntegrityError("INSERT", {}, Exception("UNIQUE constraint failed"))
        return orig_commit()

    monkeypatch.setattr(db_session, "commit", commit_once_fail)
    v2 = create_prompt_version(db_session, prompt.id, PromptVersionCreate(content="v2"))
    assert calls["n"] == 2
    assert v2.version_number == 2

    def commit_always_fail():
        raise IntegrityError("INSERT", {}, Exception("UNIQUE constraint failed"))

    monkeypatch.setattr(db_session, "commit", commit_always_fail)
    with pytest.raises(ConflictError):
        create_prompt_version(db_session, prompt.id, PromptVersionCreate(content="v3"), max_retries=2)
