"""API that routes complaints, stores the results and collects corrections."""

import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import joblib
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from complaint_router.api.database import Complaint, connect
from complaint_router.labels import DEPARTMENTS

Department = StrEnum("Department", {name: name for name in DEPARTMENTS})


class ComplaintIn(BaseModel):
    text: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=10, max_length=20_000)
    ] = Field(examples=["A collector keeps calling me about a debt that is not mine."])


class FeedbackIn(BaseModel):
    complaint_id: str
    department: Department


class Suggestion(BaseModel):
    department: str
    confidence: float


class ComplaintOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: str
    created_at: datetime
    text: str
    predicted_department: str
    confidence: float
    suggestions: list[Suggestion]
    routed_automatically: bool
    model_version: str
    final_department: str | None


class Stats(BaseModel):
    received: int
    routed_automatically: int
    waiting_for_review: int
    corrected: int


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = joblib.load(os.environ.get("MODEL_PATH", "outputs/model.joblib"))
    app.state.model_version = os.environ.get("MODEL_VERSION", "local")
    app.state.threshold = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.6"))
    app.state.engine = connect()
    yield
    app.state.engine.dispose()


app = FastAPI(title="Complaint Router", version=os.environ.get("API_VERSION", "dev"), lifespan=lifespan)


def get_session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine, expire_on_commit=False) as session:
        yield session


Db = Annotated[Session, Depends(get_session)]


@app.get("/", include_in_schema=False)
def employee_screen() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health", tags=["status"])
def health() -> dict[str, str]:
    """The process is alive."""
    return {"status": "ok"}


@app.get("/ready", tags=["status"])
def ready(db: Db, request: Request) -> dict[str, str]:
    """The model is loaded and the database answers."""
    try:
        db.execute(text("SELECT 1"))
    except Exception as error:
        raise HTTPException(503, "Database unavailable") from error
    return {
        "status": "ready",
        "api_version": request.app.version,
        "model_version": request.app.state.model_version,
    }


@app.post("/predict", tags=["complaints"], status_code=201)
def predict(body: ComplaintIn, db: Db, request: Request) -> ComplaintOut:
    """Predict the department. Low-confidence complaints wait for an employee."""
    state = request.app.state
    scores = state.model.predict_proba([body.text])[0]
    ranked = sorted(zip(state.model.classes_, scores, strict=True), key=lambda x: -x[1])
    department, confidence = str(ranked[0][0]), float(ranked[0][1])
    automatic = confidence >= state.threshold
    complaint = Complaint(
        text=body.text,
        predicted_department=department,
        confidence=confidence,
        suggestions=[
            {"department": str(name), "confidence": float(score)} for name, score in ranked[:3]
        ],
        routed_automatically=automatic,
        model_version=state.model_version,
        final_department=department if automatic else None,
    )
    db.add(complaint)
    db.commit()
    return ComplaintOut.model_validate(complaint)


@app.post("/feedback", tags=["complaints"])
def feedback(body: FeedbackIn, db: Db) -> ComplaintOut:
    """Confirm or correct a department. The correction is stored."""
    complaint = db.get(Complaint, body.complaint_id)
    if complaint is None:
        raise HTTPException(404, "Complaint not found")
    complaint.final_department = body.department.value
    complaint.reviewed_at = datetime.now(UTC)
    db.commit()
    return ComplaintOut.model_validate(complaint)


@app.get("/complaints", tags=["complaints"])
def list_complaints(
    db: Db,
    waiting: Annotated[bool, Query(description="Only complaints that need review")] = False,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[ComplaintOut]:
    query = select(Complaint).order_by(Complaint.created_at.desc()).limit(limit)
    if waiting:
        query = query.where(Complaint.final_department.is_(None))
    return [ComplaintOut.model_validate(row) for row in db.scalars(query)]


@app.get("/departments", tags=["complaints"])
def departments() -> list[str]:
    return DEPARTMENTS


@app.get("/stats", tags=["complaints"])
def stats(db: Db) -> Stats:
    def count(*conditions) -> int:
        return db.scalar(select(func.count()).select_from(Complaint).where(*conditions))

    return Stats(
        received=count(),
        routed_automatically=count(Complaint.routed_automatically.is_(True)),
        waiting_for_review=count(Complaint.final_department.is_(None)),
        corrected=count(
            Complaint.reviewed_at.is_not(None),
            Complaint.final_department != Complaint.predicted_department,
        ),
    )
