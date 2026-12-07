"""SQLite database engine, session factory, and initialization helpers."""

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from backend.config import settings


def _build_engine(db_url: str | None = None):
    url = db_url or settings.database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    eng = create_engine(url, connect_args=connect_args, future=True)

    if url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()

    return eng


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


class Base(DeclarativeBase):
    """Base declarative class for all ORM models."""


def _ensure_sqlite_columns(target_engine) -> None:
    """Idempotently add new columns to existing SQLite databases."""
    if target_engine.dialect.name != "sqlite":
        return

    migrations = {
        "execution_runs": {
            "include_reference_context": "BOOLEAN NOT NULL DEFAULT 1",
        },
        "judge_evaluations": {
            "judge_model_used": "TEXT NOT NULL DEFAULT ''",
            "used_fallback": "BOOLEAN NOT NULL DEFAULT 0",
        },
        "regression_reports": {
            "errored_count": "INTEGER NOT NULL DEFAULT 0",
            "errored_case_ids": "JSON NOT NULL DEFAULT '[]'",
            "baseline_errored_count": "INTEGER NOT NULL DEFAULT 0",
            "candidate_errored_count": "INTEGER NOT NULL DEFAULT 0",
            "baseline_errored_case_ids": "JSON NOT NULL DEFAULT '[]'",
            "candidate_errored_case_ids": "JSON NOT NULL DEFAULT '[]'",
            "aligned_case_count": "INTEGER NOT NULL DEFAULT 0",
            "baseline_total_cases": "INTEGER NOT NULL DEFAULT 0",
            "candidate_total_cases": "INTEGER NOT NULL DEFAULT 0",
            "baseline_evaluated_cases": "INTEGER NOT NULL DEFAULT 0",
            "candidate_evaluated_cases": "INTEGER NOT NULL DEFAULT 0",
            "baseline_passed_count": "INTEGER NOT NULL DEFAULT 0",
            "candidate_passed_count": "INTEGER NOT NULL DEFAULT 0",
            "completeness_status": "TEXT NOT NULL DEFAULT 'COMPLETE'",
            "aligned_avg_label": "TEXT NOT NULL DEFAULT ''",
            "baseline_pass_rate_display": "TEXT NOT NULL DEFAULT ''",
            "candidate_pass_rate_display": "TEXT NOT NULL DEFAULT ''",
            "parity_warnings": "JSON NOT NULL DEFAULT '[]'",
        },
    }
    with target_engine.begin() as conn:
        for table_name, needed in migrations.items():
            rows = conn.exec_driver_sql(f"PRAGMA table_info({table_name})").fetchall()
            if not rows:
                continue
            existing = {row[1] for row in rows}
            for col_name, col_def in needed.items():
                if col_name not in existing:
                    conn.exec_driver_sql(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")

        # Backfill completeness_status for historical regression_reports rows
        reg_rows = conn.exec_driver_sql("PRAGMA table_info(regression_reports)").fetchall()
        if reg_rows:
            conn.exec_driver_sql(
                """
                UPDATE regression_reports
                SET completeness_status = 'INCOMPLETE'
                WHERE (errored_count > 0 OR overall_status = 'INCOMPLETE')
                  AND completeness_status != 'INCOMPLETE'
                """
            )

        # Backfill blank judge_model_used on pre-Phase-B evaluations from parent execution_runs
        je_rows = conn.exec_driver_sql("PRAGMA table_info(judge_evaluations)").fetchall()
        if je_rows:
            conn.exec_driver_sql(
                """
                UPDATE judge_evaluations
                SET judge_model_used = (
                    SELECT er.judge_provider || '/' || er.judge_model
                    FROM generated_responses gr
                    JOIN execution_runs er ON er.id = gr.run_id
                    WHERE gr.id = judge_evaluations.response_id
                )
                WHERE judge_model_used = '' AND used_fallback = 0
                """
            )


def init_db(target_engine=None) -> None:
    """Create all database tables if they do not exist."""
    import backend.models  # noqa: F401
    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)
    _ensure_sqlite_columns(eng)


def get_db():
    """FastAPI dependency yielding a transactional database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
