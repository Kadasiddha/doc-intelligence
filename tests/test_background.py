import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from app.Services.background import (
    PipelineQueueError,
    enqueue_pipeline_step,
    run_pipeline_step,
)


class PipelineQueueTests(unittest.TestCase):
    def test_enqueues_with_document_id_and_returns_job_id(self):
        document_id = uuid4()
        with patch.object(run_pipeline_step, "delay", return_value=SimpleNamespace(id="job-1")) as delay:
            job_id = enqueue_pipeline_step(document_id, "markdown")

        self.assertEqual(job_id, "job-1")
        delay.assert_called_once_with(str(document_id), "markdown")

    def test_queue_failure_marks_pipeline_failed_and_surfaces_error(self):
        document_id = uuid4()
        with patch.object(run_pipeline_step, "delay", side_effect=ConnectionError("redis down")), \
             patch("app.Services.background._mark_failed") as mark_failed:
            with self.assertRaises(PipelineQueueError):
                enqueue_pipeline_step(document_id, "tables")

        mark_failed.assert_called_once_with(
            document_id,
            "TABLES_EXTRACTION_FAILED",
            "Could not enqueue pipeline job: redis down",
        )

    def test_rejects_unknown_pipeline_step(self):
        with self.assertRaisesRegex(ValueError, "Unknown pipeline step"):
            enqueue_pipeline_step(uuid4(), "unknown")


if __name__ == "__main__":
    unittest.main()
