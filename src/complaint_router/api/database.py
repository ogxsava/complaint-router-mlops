"""Stores every prediction and the employee's decision."""

import os
import uuid
from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Engine, String, Text, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Complaint(Base):
    __tablename__ = "complaints"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )
    text: Mapped[str] = mapped_column(Text)
    predicted_department: Mapped[str] = mapped_column(String(50))
    confidence: Mapped[float]
    suggestions: Mapped[list] = mapped_column(JSON)
    routed_automatically: Mapped[bool]
    model_version: Mapped[str] = mapped_column(String(50))
    final_department: Mapped[str | None] = mapped_column(String(50))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


def connect() -> Engine:
    url = os.environ.get("DATABASE_URL", "sqlite:///complaints.db")
    engine = create_engine(url, pool_pre_ping=True)
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            # Several API replicas can start at once; only one may create the table
            connection.execute(text("SELECT pg_advisory_xact_lock(7301)"))
        Base.metadata.create_all(connection)
    return engine
