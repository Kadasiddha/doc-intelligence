from app.DBModels.document import Document
from app.Configuration.DBSession import SessionLocal
from app.Services.filetype import detect_filetype
from app.Services.exceptions import UnsupportedFileTypeError
import hashlib
from sqlalchemy import select
from uuid import UUID

class DocumentService:

    def upload_document(self, filename:str, pdf_bytes: bytes):
        if detect_filetype(pdf_bytes, filename) is None:
            raise UnsupportedFileTypeError(
                "Unsupported file type. Only PDF, JPEG, PNG, and Excel (.xlsx) are supported."
            )

        session = SessionLocal()
        try:
            document_hash = hashlib.sha256(pdf_bytes).hexdigest()

            existing_document = session.scalar(
                select(Document).where(
                    Document.document_hash == document_hash
                )
            )

            if existing_document:
                raise ValueError("Document already exists.")

            document=Document(
                total_page_number = 0,
                document_name=filename,
                process_stage = "UPLOADED",
                document_bytes=pdf_bytes,
                document_hash = document_hash
            )
            session.add(document)
            session.commit()
            session.refresh(document)

            return document.document_id
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def get_document(self, document_id: UUID) -> dict:
        session = SessionLocal()
        try:
            document = session.scalar(
                select(Document).where(Document.document_id == document_id)
            )
            if document is None:
                raise ValueError("Document not found")
            return self._to_dict(document)
        finally:
            session.close()

    def get_all_documents(self) -> list[dict]:
        session = SessionLocal()
        try:
            documents = session.scalars(
                select(Document).order_by(Document.create_date.desc())
            ).all()
            return [self._to_dict(document) for document in documents]
        finally:
            session.close()

    def _to_dict(self, document: Document) -> dict:
        return {
            "document_id": document.document_id,
            "document_name": document.document_name,
            "total_page_number": document.total_page_number,
            "process_stage": document.process_stage,
            "process_note": document.process_note,
            "document_hash": document.document_hash,
            "create_date": document.create_date,
            "update_date": document.update_date,
        }
