"""Prompt family management, immutable versioning, concurrency safety, and diff calculation."""

import difflib
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from backend.models import ExecutionRun, Prompt, PromptVersion
from backend.schemas import DiffLineOut, PromptCreate, PromptDiffOut, PromptUpdate, PromptVersionCreate


class ConflictError(ValueError):
    """Raised when a resource conflicts with an existing record or constraint."""


def create_prompt(db: Session, payload: PromptCreate) -> Prompt:
    existing = db.query(Prompt).filter(Prompt.name == payload.name.strip()).first()
    if existing:
        raise ConflictError(f"Prompt '{payload.name}' already exists.")

    prompt = Prompt(
        name=payload.name.strip(),
        description=payload.description.strip(),
    )
    db.add(prompt)
    try:
        db.flush()
        if payload.initial_content and payload.initial_content.strip():
            version = PromptVersion(
                prompt_id=prompt.id,
                version_number=1,
                content=payload.initial_content.strip(),
                change_note=payload.change_note.strip() or "Initial version",
            )
            db.add(version)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(f"Prompt '{payload.name}' already exists.") from exc

    return get_prompt(db, prompt.id)


def list_prompts(
    db: Session,
    search: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Prompt]:
    query = db.query(Prompt).options(selectinload(Prompt.versions)).order_by(Prompt.created_at.desc())
    if search:
        pattern = f"%{search.strip()}%"
        query = query.filter(Prompt.name.ilike(pattern) | Prompt.description.ilike(pattern))
    return query.offset(offset).limit(limit).all()


def get_prompt(db: Session, prompt_id: int) -> Prompt | None:
    return (
        db.query(Prompt)
        .options(selectinload(Prompt.versions))
        .filter(Prompt.id == prompt_id)
        .first()
    )


def update_prompt(db: Session, prompt_id: int, payload: PromptUpdate) -> Prompt:
    prompt = db.query(Prompt).filter(Prompt.id == prompt_id).first()
    if not prompt:
        raise LookupError(f"Prompt {prompt_id} not found.")

    if payload.name is not None:
        new_name = payload.name.strip()
        dup = db.query(Prompt).filter(Prompt.name == new_name, Prompt.id != prompt_id).first()
        if dup:
            raise ConflictError(f"Prompt '{new_name}' already exists.")
        prompt.name = new_name
    if payload.description is not None:
        prompt.description = payload.description.strip()

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Prompt name conflicts with an existing prompt.") from exc
    return get_prompt(db, prompt_id)


def delete_prompt(db: Session, prompt_id: int) -> None:
    prompt = db.query(Prompt).options(selectinload(Prompt.versions)).filter(Prompt.id == prompt_id).first()
    if not prompt:
        raise LookupError(f"Prompt {prompt_id} not found.")

    version_ids = [v.id for v in prompt.versions]
    if version_ids:
        used_run = db.query(ExecutionRun.id).filter(ExecutionRun.prompt_version_id.in_(version_ids)).first()
        if used_run is not None:
            raise ConflictError(
                "Cannot delete prompt because one or more of its versions are referenced by evaluation runs."
            )

    db.delete(prompt)
    db.commit()


def create_prompt_version(
    db: Session,
    prompt_id: int,
    payload: PromptVersionCreate,
    max_retries: int = 3,
) -> PromptVersion:
    for attempt in range(max_retries):
        prompt = db.query(Prompt).filter(Prompt.id == prompt_id).first()
        if not prompt:
            raise LookupError(f"Prompt {prompt_id} not found.")

        max_ver = (
            db.query(func.max(PromptVersion.version_number))
            .filter(PromptVersion.prompt_id == prompt_id)
            .scalar()
        )
        next_version = (max_ver or 0) + 1

        version = PromptVersion(
            prompt_id=prompt_id,
            version_number=next_version,
            content=payload.content.strip(),
            change_note=payload.change_note.strip() or f"Version {next_version}",
        )
        db.add(version)
        try:
            db.commit()
            db.refresh(version)
            return version
        except IntegrityError as exc:
            db.rollback()
            if attempt == max_retries - 1:
                raise ConflictError(
                    f"Concurrent version number conflict on prompt {prompt_id}; please retry."
                ) from exc

    raise ConflictError(f"Could not allocate version number for prompt {prompt_id}.")


def compute_version_diff(db: Session, prompt_id: int, v1_id: int, v2_id: int) -> PromptDiffOut:
    prompt = db.query(Prompt).filter(Prompt.id == prompt_id).first()
    if not prompt:
        raise LookupError(f"Prompt {prompt_id} not found.")

    ver1 = (
        db.query(PromptVersion)
        .filter(PromptVersion.id == v1_id, PromptVersion.prompt_id == prompt_id)
        .first()
    )
    ver2 = (
        db.query(PromptVersion)
        .filter(PromptVersion.id == v2_id, PromptVersion.prompt_id == prompt_id)
        .first()
    )
    if not ver1 or not ver2:
        raise LookupError("Both prompt versions must exist and belong to the specified prompt.")

    lines1 = ver1.content.splitlines()
    lines2 = ver2.content.splitlines()

    diff_lines = list(
        difflib.unified_diff(
            lines1,
            lines2,
            fromfile=f"v{ver1.version_number}",
            tofile=f"v{ver2.version_number}",
            lineterm="",
        )
    )
    unified_text = "\n".join(diff_lines)

    added_count = 0
    removed_count = 0
    structured_lines: list[DiffLineOut] = []

    for idx, line in enumerate(diff_lines):
        is_header = (
            (idx == 0 and line.startswith("--- "))
            or (idx == 1 and line.startswith("+++ "))
            or line.startswith("@@ ")
        )
        if is_header:
            structured_lines.append(DiffLineOut(line_type="header", content=line))
        elif line.startswith("+"):
            added_count += 1
            structured_lines.append(DiffLineOut(line_type="added", content=line[1:]))
        elif line.startswith("-"):
            removed_count += 1
            structured_lines.append(DiffLineOut(line_type="removed", content=line[1:]))
        else:
            structured_lines.append(DiffLineOut(line_type="context", content=line[1:] if line.startswith(" ") else line))

    return PromptDiffOut(
        prompt_id=prompt.id,
        prompt_name=prompt.name,
        v1_id=ver1.id,
        v1_number=ver1.version_number,
        v2_id=ver2.id,
        v2_number=ver2.version_number,
        unified_diff=unified_text,
        added_lines=added_count,
        removed_lines=removed_count,
        lines=structured_lines,
    )
