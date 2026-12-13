import base64
import threading
import unittest
from io import BytesIO

from fastapi import HTTPException
from PIL import Image

from ocr_host.server import _request_content, app, chat_completions


def _image_data_url():
    buffer = BytesIO()
    Image.new("RGB", (1, 1), color="white").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class OCRHostServerTests(unittest.TestCase):
    def test_extracts_data_url_images_and_prompt(self):
        images, prompt = _request_content({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _image_data_url()}},
                    {"type": "text", "text": "<PAGE><image>Multi page parsing."},
                ],
            }]
        })

        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].mode, "RGB")
        self.assertEqual(prompt, "<PAGE><image>Multi page parsing.")

    def test_rejects_non_data_image_urls(self):
        with self.assertRaises(HTTPException) as raised:
            _request_content({
                "messages": [{
                    "content": [{
                        "type": "image_url",
                        "image_url": {"url": "https://example.test/image.png"},
                    }]
                }]
            })

        self.assertEqual(raised.exception.status_code, 400)

    def test_openai_compatible_endpoint_calls_model_and_returns_text(self):
        class FakeModel:
            def infer(self, tokenizer, **kwargs):
                self.kwargs = kwargs
                return {"text": "<PAGE>recognized", "finish_reason": "length"}

        model = FakeModel()
        app.state.runtime = {"model": model, "tokenizer": object(), "device": "cpu"}
        app.state.inference_lock = threading.Lock()
        self.addCleanup(delattr, app.state, "runtime")
        self.addCleanup(delattr, app.state, "inference_lock")

        response = chat_completions({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _image_data_url()}},
                    {"type": "text", "text": "<PAGE><image>Multi page parsing."},
                ],
            }],
            "max_tokens": 100,
        })

        self.assertEqual(response["choices"][0]["message"]["content"], "<PAGE>recognized")
        self.assertEqual(response["choices"][0]["finish_reason"], "length")
        self.assertEqual(model.kwargs["max_new_tokens"], 100)
        self.assertTrue(model.kwargs["eval_mode"])
        self.assertTrue(model.kwargs["return_dict"])

    def test_multi_page_inference_uses_base_mode(self):
        class FakeModel:
            def infer(self, tokenizer, **kwargs):
                self.kwargs = kwargs
                return {"text": "<PAGE>one<PAGE>two", "finish_reason": "stop"}

        model = FakeModel()
        app.state.runtime = {"model": model, "tokenizer": object(), "device": "cpu"}
        app.state.inference_lock = threading.Lock()
        self.addCleanup(delattr, app.state, "runtime")
        self.addCleanup(delattr, app.state, "inference_lock")
        data_url = _image_data_url()

        chat_completions({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "<PAGE><image><PAGE><image>Multi page parsing."},
                ],
            }],
            "images_config": {"crop_mode": True},
        })

        self.assertFalse(model.kwargs["crop_mode"])


if __name__ == "__main__":
    unittest.main()
