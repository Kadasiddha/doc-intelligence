import logging
import os
from uuid import UUID

from celery import Celery
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_STEPS = {
    "markdown": "MARKDOWN_EXTRACTION_FAILED",
    "tables": "TABLES_EXTRACTION_FAILED",
}

celery_app = Celery(
    "doc-intelligence",
    broker=os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0"),
    backend=os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1"),
)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    result_expires=3600,
    task_track_started=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    broker_transport_options={"visibility_timeout": 21600},
)


class PipelineQueueError(RuntimeError):
    pass


def _mark_failed(document_id: UUID, failed_stage: str, message: str) -> None:
    from sqlalchemy import select

    from app.Configuration.DBSession import SessionLocal
    from app.DBModels.document import Document

    session = SessionLocal()
    try:
        document = session.scalar(
            select(Document).where(Document.document_id == document_id)
        )
        if document is not None:
            document.process_stage = failed_stage
            document.process_note = message
            session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def enqueue_pipeline_step(document_id: UUID, step: str) -> str:
    try:
        failed_stage = _STEPS[step]
    except KeyError as ex:
        raise ValueError(f"Unknown pipeline step: {step}") from ex

    try:
        result = run_pipeline_step.delay(str(document_id), step)
    except Exception as ex:
        logger.exception("Could not enqueue %s for document %s", step, document_id)
        _mark_failed(document_id, failed_stage, f"Could not enqueue pipeline job: {ex}")
        raise PipelineQueueError("Pipeline job queue is unavailable") from ex
    return result.id


@celery_app.task(
    bind=True,
    name="app.Services.background.run_pipeline_step",
    max_retries=2,
)
def run_pipeline_step(self, document_id: str, step: str) -> None:
    try:
        failed_stage = _STEPS[step]
    except KeyError as ex:
        raise ValueError(f"Unknown pipeline step: {step}") from ex

    parsed_document_id = UUID(document_id)
    try:
        from app.Services.pageservice import PageService

        page_service = PageService()
        if step == "markdown":
            page_service.extract_markdown(parsed_document_id)
        else:
            page_service.extract_tables(parsed_document_id)
    except Exception as ex:
        logger.exception(
            "Pipeline step %s failed for document %s (attempt %s)",
            step,
            document_id,
            self.request.retries + 1,
        )
        if self.request.retries < self.max_retries:
            raise self.retry(
                exc=ex,
                countdown=min(60, 2 ** (self.request.retries + 1)),
            )
        _mark_failed(parsed_document_id, failed_stage, str(ex))
        raise
