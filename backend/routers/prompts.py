"""API endpoints for Prompt creation, edit/delete, immutable versioning, and version diffs."""

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.schemas import (
    PromptCreate,
    PromptDiffOut,
    PromptOut,
    PromptUpdate,
    PromptVersionCreate,
    PromptVersionOut,
)
from backend.services.prompt_service import (
    ConflictError,
    compute_version_diff,
    create_prompt,
    create_prompt_version,
    delete_prompt,
    get_prompt,
    list_prompts,
    update_prompt,
)

router = APIRouter(prefix="/prompts", tags=["Prompts & Versioning"])


@router.post("", response_model=PromptOut, status_code=status.HTTP_201_CREATED)
def create_prompt_endpoint(payload: PromptCreate, db: Session = Depends(get_db)):
    try:
        return create_prompt(db, payload)
    except (ConflictError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("", response_model=list[PromptOut])
def list_prompts_endpoint(
    search: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    return list_prompts(db, search=search, limit=limit, offset=offset)


@router.get("/{prompt_id}", response_model=PromptOut)
def get_prompt_endpoint(prompt_id: int, db: Session = Depends(get_db)):
    prompt = get_prompt(db, prompt_id)
    if not prompt:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prompt not found.")
    return prompt


@router.patch("/{prompt_id}", response_model=PromptOut)
def update_prompt_endpoint(prompt_id: int, payload: PromptUpdate, db: Session = Depends(get_db)):
    try:
        return update_prompt(db, prompt_id, payload)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ConflictError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.delete("/{prompt_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_prompt_endpoint(prompt_id: int, db: Session = Depends(get_db)):
    try:
        delete_prompt(db, prompt_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ConflictError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/{prompt_id}/versions", response_model=PromptVersionOut, status_code=status.HTTP_201_CREATED)
def create_prompt_version_endpoint(
    prompt_id: int,
    payload: PromptVersionCreate,
    db: Session = Depends(get_db),
):
    try:
        return create_prompt_version(db, prompt_id, payload)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ConflictError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("/{prompt_id}/diff", response_model=PromptDiffOut)
def diff_prompt_versions_endpoint(
    prompt_id: int,
    v1: int = Query(..., description="Baseline PromptVersion ID"),
    v2: int = Query(..., description="Candidate PromptVersion ID"),
    db: Session = Depends(get_db),
):
    try:
        return compute_version_diff(db, prompt_id, v1, v2)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
