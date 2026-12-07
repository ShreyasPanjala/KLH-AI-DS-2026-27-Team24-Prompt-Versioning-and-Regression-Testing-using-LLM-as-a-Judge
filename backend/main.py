"""FastAPI application entrypoint for Prompt Versioning & Regression Testing."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.database import SessionLocal, init_db
from backend.routers import prompts, regressions, runs, test_cases
from backend.services.executor import reconcile_interrupted_runs


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    db = SessionLocal()
    try:
        reconcile_interrupted_runs(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title="Prompt Versioning & Regression Testing API",
    description="LLM-as-a-Judge evaluation and regression comparison platform.",
    version="1.0.0",
    lifespan=lifespan,
)

allow_origins = settings.cors_allow_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials="*" not in allow_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok"}


app.include_router(prompts.router, prefix="/api/v1")
app.include_router(test_cases.router, prefix="/api/v1")
app.include_router(runs.router, prefix="/api/v1")
app.include_router(regressions.router, prefix="/api/v1")
