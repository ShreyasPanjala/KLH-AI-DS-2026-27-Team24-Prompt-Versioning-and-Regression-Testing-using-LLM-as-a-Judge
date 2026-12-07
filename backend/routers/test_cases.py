"""API endpoints for Test Collections and Test Cases."""

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from backend.database import get_db
from backend.models import ExecutionRun, GeneratedResponse, TestCase, TestCollection
from backend.schemas import (
    TestCaseCreate,
    TestCaseOut,
    TestCaseUpdate,
    TestCollectionCreate,
    TestCollectionImport,
    TestCollectionOut,
    TestCollectionUpdate,
)

router = APIRouter(tags=["Test Collections & Cases"])


@router.post("/collections", response_model=TestCollectionOut, status_code=status.HTTP_201_CREATED)
def create_collection_endpoint(payload: TestCollectionCreate, db: Session = Depends(get_db)):
    existing = db.query(TestCollection).filter(TestCollection.name == payload.name.strip()).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Collection '{payload.name}' already exists.",
        )

    collection = TestCollection(
        name=payload.name.strip(),
        description=payload.description.strip(),
    )
    db.add(collection)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Collection '{payload.name}' already exists.",
        ) from exc
    db.refresh(collection)
    return (
        db.query(TestCollection)
        .options(selectinload(TestCollection.test_cases))
        .filter(TestCollection.id == collection.id)
        .first()
    )


@router.get("/collections", response_model=list[TestCollectionOut])
def list_collections_endpoint(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    return (
        db.query(TestCollection)
        .options(selectinload(TestCollection.test_cases))
        .order_by(TestCollection.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


@router.get("/collections/{collection_id}", response_model=TestCollectionOut)
def get_collection_endpoint(collection_id: int, db: Session = Depends(get_db)):
    collection = (
        db.query(TestCollection)
        .options(selectinload(TestCollection.test_cases))
        .filter(TestCollection.id == collection_id)
        .first()
    )
    if not collection:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found.")
    return collection


@router.patch("/collections/{collection_id}", response_model=TestCollectionOut)
def update_collection_endpoint(
    collection_id: int,
    payload: TestCollectionUpdate,
    db: Session = Depends(get_db),
):
    collection = db.query(TestCollection).filter(TestCollection.id == collection_id).first()
    if not collection:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found.")

    if payload.name is not None:
        new_name = payload.name.strip()
        dup = db.query(TestCollection).filter(TestCollection.name == new_name, TestCollection.id != collection_id).first()
        if dup:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Collection '{new_name}' already exists.")
        collection.name = new_name
    if payload.description is not None:
        collection.description = payload.description.strip()

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Collection name already exists.") from exc
    return get_collection_endpoint(collection_id, db)


@router.delete("/collections/{collection_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_collection_endpoint(collection_id: int, db: Session = Depends(get_db)):
    collection = (
        db.query(TestCollection)
        .options(selectinload(TestCollection.test_cases))
        .filter(TestCollection.id == collection_id)
        .first()
    )
    if not collection:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found.")

    used_run = db.query(ExecutionRun.id).filter(ExecutionRun.collection_id == collection_id).first()
    if used_run is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete collection because it is referenced by existing evaluation runs.",
        )

    case_ids = [tc.id for tc in collection.test_cases]
    if case_ids:
        used_resp = db.query(GeneratedResponse.id).filter(GeneratedResponse.test_case_id.in_(case_ids)).first()
        if used_resp is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot delete collection because one or more test cases are referenced by evaluation responses.",
            )

    db.delete(collection)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/collections/{collection_id}/cases",
    response_model=TestCaseOut,
    status_code=status.HTTP_201_CREATED,
)
def add_test_case_endpoint(
    collection_id: int,
    payload: TestCaseCreate,
    db: Session = Depends(get_db),
):
    collection = db.query(TestCollection).filter(TestCollection.id == collection_id).first()
    if not collection:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found.")

    case = TestCase(
        collection_id=collection_id,
        title=payload.title.strip(),
        input_query=payload.input_query.strip(),
        reference_context=payload.reference_context.strip(),
        expected_output=payload.expected_output.strip(),
        evaluation_criteria=payload.evaluation_criteria.strip(),
        tags_json=payload.tags,
    )
    db.add(case)
    db.commit()
    db.refresh(case)
    return case


@router.post(
    "/collections/{collection_id}/import",
    response_model=list[TestCaseOut],
    status_code=status.HTTP_201_CREATED,
)
def import_test_cases_endpoint(
    collection_id: int,
    payload: TestCollectionImport,
    db: Session = Depends(get_db),
):
    collection = db.query(TestCollection).filter(TestCollection.id == collection_id).first()
    if not collection:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found.")

    created: list[TestCase] = []
    for item in payload.cases:
        case = TestCase(
            collection_id=collection_id,
            title=item.title.strip(),
            input_query=item.input_query.strip(),
            reference_context=item.reference_context.strip(),
            expected_output=item.expected_output.strip(),
            evaluation_criteria=item.evaluation_criteria.strip(),
            tags_json=item.tags,
        )
        db.add(case)
        created.append(case)

    db.commit()
    for case in created:
        db.refresh(case)
    return created


@router.patch("/cases/{case_id}", response_model=TestCaseOut)
def update_test_case_endpoint(
    case_id: int,
    payload: TestCaseUpdate,
    db: Session = Depends(get_db),
):
    case = db.query(TestCase).filter(TestCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test case not found.")

    if payload.title is not None:
        case.title = payload.title.strip()
    if payload.input_query is not None:
        case.input_query = payload.input_query.strip()
    if payload.reference_context is not None:
        case.reference_context = payload.reference_context.strip()
    if payload.expected_output is not None:
        case.expected_output = payload.expected_output.strip()
    if payload.evaluation_criteria is not None:
        case.evaluation_criteria = payload.evaluation_criteria.strip()
    if payload.tags is not None:
        case.tags_json = payload.tags
    if payload.is_active is not None:
        case.is_active = payload.is_active

    db.commit()
    db.refresh(case)
    return case


@router.delete("/cases/{case_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_test_case_endpoint(case_id: int, db: Session = Depends(get_db)):
    case = db.query(TestCase).filter(TestCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test case not found.")

    used_resp = db.query(GeneratedResponse.id).filter(GeneratedResponse.test_case_id == case_id).first()
    if used_resp is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete test case because it is referenced by historical evaluation responses. Deactivate it instead.",
        )

    db.delete(case)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.patch("/cases/{case_id}/toggle", response_model=TestCaseOut)
def toggle_test_case_active(case_id: int, db: Session = Depends(get_db)):
    case = db.query(TestCase).filter(TestCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test case not found.")
    case.is_active = not case.is_active
    db.commit()
    db.refresh(case)
    return case
