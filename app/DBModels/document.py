from datetime import datetime
from sqlalchemy import Uuid,Text,LargeBinary,DateTime,func,Integer
from sqlalchemy.orm import Mapped,mapped_column
from uuid import UUID,uuid4
from app.DBModels.base import Base

class Document(Base):
    __tablename__="Documents"

    document_id: Mapped[UUID] = mapped_column(Uuid,primary_key=True,default=uuid4)
    document_name: Mapped[str] = mapped_column(Text)
    total_page_number: Mapped[int] = mapped_column(Integer)
    create_date: Mapped[datetime] = mapped_column(DateTime,server_default=func.now(),index=True)
    update_date: Mapped[datetime] = mapped_column(DateTime,server_default=func.now(),onupdate=func.now())
    process_stage: Mapped[str] = mapped_column(Text,index=True)
    document_bytes: Mapped[bytes] = mapped_column(LargeBinary)
    document_hash: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    process_note: Mapped[str | None] = mapped_column(Text,nullable=True)
    document_type: Mapped[str | None] = mapped_column(Text, nullable=True)
