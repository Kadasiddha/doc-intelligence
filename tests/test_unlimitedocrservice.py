import os
import unittest
from unittest.mock import Mock, patch

from app.Services.unlimitedocrservice import UnlimitedOCRService


class UnlimitedOCRServiceTests(unittest.TestCase):
    def test_disabled_without_endpoint(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(UnlimitedOCRService().enabled)

    def test_splits_output_into_page_sections(self):
        response = Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": "<PAGE>first page<PAGE>second page"}}]
        }
        client = Mock()
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        client.post.return_value = response

        with patch.dict(os.environ, {"UNLIMITED_OCR_URL": "http://ocr", "UNLIMITED_OCR_BATCH_PAGES": "5"}), \
             patch("app.Services.unlimitedocrservice.httpx.Client", return_value=client):
            result = UnlimitedOCRService().extract_pages([b"png1", b"png2"])

        self.assertEqual(result, ["first page", "second page"])
        payload = client.post.call_args.kwargs["json"]
        self.assertEqual(len(payload["messages"][0]["content"]), 3)

    def test_rejects_mismatched_page_count(self):
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": "<PAGE>one"}}]}
        client = Mock()
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        client.post.return_value = response

        with patch.dict(os.environ, {"UNLIMITED_OCR_URL": "http://ocr"}), \
             patch("app.Services.unlimitedocrservice.httpx.Client", return_value=client):
            with self.assertRaisesRegex(RuntimeError, "page sections"):
                UnlimitedOCRService().extract_pages([b"png1", b"png2"])

    def test_converts_layout_blocks_to_markdown(self):
        response = Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": (
                "<PAGE><BLOCK>title<LEVEL1>[0,0,100,20]<FORK>Invoice"
                "<BLOCK>text[0,20,100,40]<FORK>Amount due: $10"
            )}}]
        }
        client = Mock()
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        client.post.return_value = response

        with patch.dict(os.environ, {"UNLIMITED_OCR_URL": "http://ocr"}), \
             patch("app.Services.unlimitedocrservice.httpx.Client", return_value=client):
            result = UnlimitedOCRService().extract_pages([b"png"])

        self.assertEqual(result, ["# Invoice\n\nAmount due: $10"])


if __name__ == "__main__":
    unittest.main()
