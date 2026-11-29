from sqlalchemy.orm import Mapped,mapped_column
import uuid
from sqlalchemy import Uuid, LargeBinary, Text, DateTime, func,Integer,ForeignKey,Index,text
from datetime import datetime
from pgvector.sqlalchemy import Vector
from app.DBModels.base import Base

EMBEDDING_DIM = 768  # nomic-embed-text's output dimension, confirmed empirically

class Page(Base):
    __tablename__="Pages"
    __table_args__ = (
        Index(
            "ix_pages_page_markdown_fts",
            text("to_tsvector('english', page_markdown)"),
            postgresql_using="gin",
        ),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(Uuid,ForeignKey("Documents.document_id"),primary_key=True)
    page_number: Mapped[int] = mapped_column(Integer,primary_key=True)
    create_date: Mapped[datetime] = mapped_column(DateTime,server_default=func.now())
    update_date: Mapped[datetime] = mapped_column(DateTime,server_default=func.now(), onupdate=func.now())
    page_png: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    page_markdown: Mapped[str] = mapped_column(Text)
    process_stage: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True)
    extraction_method: Mapped[str | None] = mapped_column(Text, nullable=True)  # "native" | "ocr"

