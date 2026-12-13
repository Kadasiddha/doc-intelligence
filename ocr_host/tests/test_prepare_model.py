import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ocr_host.prepare_model import patch_model_for_device, select_device, select_dtype


class PrepareModelTests(unittest.TestCase):
    def test_patches_only_the_expected_cuda_mask_moves_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_file = Path(temp_dir) / "modeling_unlimitedocr.py"
            model_file.write_text(
                "images_seq_mask[idx].unsqueeze(-1).cuda()\n"
                "images_seq_mask[0].unsqueeze(-1).cuda()\n",
                encoding="utf-8",
            )

            patch_model_for_device(temp_dir)
            patched = model_file.read_text(encoding="utf-8")
            patch_model_for_device(temp_dir)

            self.assertIn("images_seq_mask[idx].unsqueeze(-1).to(inputs_embeds.device)", patched)
            self.assertIn("images_seq_mask[0].unsqueeze(-1).to(inputs_embeds.device)", patched)

    def test_rejects_unexpected_upstream_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            (Path(temp_dir) / "modeling_unlimitedocr.py").write_text("changed upstream code")
            with self.assertRaisesRegex(RuntimeError, "Unexpected Unlimited-OCR model source"):
                patch_model_for_device(temp_dir)

    def test_selects_available_device_and_dtype(self):
        torch_module = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            float16="fp16",
            bfloat16="bf16",
            float32="fp32",
        )

        self.assertEqual(select_device(torch_module), "mps")
        self.assertEqual(select_dtype(torch_module, "mps"), "fp16")
        self.assertEqual(select_device(torch_module, "cpu"), "cpu")


if __name__ == "__main__":
    unittest.main()
