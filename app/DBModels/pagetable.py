import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from pgvector.sqlalchemy import Vector

from app.DBModels.base import Base
from app.DBModels.page import EMBEDDING_DIM


class PageTable(Base):
    __tablename__ = "PageTables"
    __table_args__ = (
        ForeignKeyConstraint(
            ["document_id", "page_number"],
            ["Pages.document_id", "Pages.page_number"],
        ),
        Index(
            "ix_pagetables_table_text_fts",
            text("to_tsvector('english', table_text)"),
            postgresql_using="gin",
        ),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    page_number: Mapped[int] = mapped_column(Integer, primary_key=True)
    # Which detected table on the page (1-based) -- several PageTable rows can
    # share a table_index, since one detected table (e.g. a multi-row LLM-
    # structured table) commonly expands into several records.
    table_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    # Which record within that table (1-based) -- distinguishes multiple
    # records from the same detected table.
    record_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    create_date: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    # One structured record extracted from the table (snake_case field -> value).
    fields: Mapped[dict] = mapped_column(JSONB)
    # Flattened "key: value, key: value" text -- used for full-text/vector search.
    table_text: Mapped[str] = mapped_column(Text)
    # "key_value" (deterministic 2-column parse) | "llm_structured" | "raw_fallback"
    extraction_method: Mapped[str] = mapped_column(Text)
    # False means process_table_safe fell back to raw rows -- surfaced as needs_review.
    validated: Mapped[bool] = mapped_column(Boolean)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
