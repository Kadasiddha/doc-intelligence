import logging
from typing import Callable
from uuid import UUID

from sqlalchemy import select

from app.Configuration.DBSession import SessionLocal
from app.DBModels.document import Document

logger = logging.getLogger(__name__)


def run_pipeline_step(document_id: UUID, failed_stage: str, work: Callable[[], None]) -> None:
    try:
        work()
    except Exception as ex:
        logger.exception("Background pipeline step failed for document %s", document_id)
        session = SessionLocal()
        try:
            document = session.scalar(
                select(Document).where(Document.document_id == document_id)
            )
            if document is not None:
                document.process_stage = failed_stage
                document.process_note = str(ex)
                session.commit()
        except Exception:
            session.rollback()
        finally:
            session.close()
