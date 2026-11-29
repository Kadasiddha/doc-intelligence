import os
import tempfile
import threading
from contextlib import contextmanager
from io import BytesIO

from PIL import Image

# PaddlePaddle's CPU inference engine on ARM64 Linux segfaults under
# concurrent calls (confirmed: PaddleOCR#18204, same paddlepaddle version,
# same FastAPI/uvicorn thread-pool architecture as this app). Every call into
# PaddleOCR or img2table (construction and inference alike) must hold this
# lock -- it is process-wide and intentionally coarse-grained.
PADDLE_INFERENCE_LOCK = threading.Lock()

# Pages are rendered at 3x zoom (page.py RENDER_SCALE) for OCR accuracy, which
# produces large images (e.g. ~1800x2400). PaddlePaddle's CPU conv kernels
# have a known boundary-condition bug on large images for the PP-OCRv5
# models used here (PaddleOCR#16609), fixed only in post-3.2.2 nightlies.
# Downscaling before handing an image to Paddle is the maintainer's own
# suggested stopgap -- applied only to the copy fed to Paddle, never to the
# stored page_png (used for UI display and should stay full-resolution).
PADDLE_MAX_DIMENSION = 1200


@contextmanager
def temp_png_file(page_png: bytes):
    """PaddleOCR/img2table's documented and notebook-proven input is a file path --
    write already-rendered page bytes out to a temp file rather than guessing at
    in-memory-bytes support that isn't confirmed for either library."""
    fd, path = tempfile.mkstemp(suffix=".png")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(page_png)
        yield path
    finally:
        os.remove(path)


def downscale_for_paddle(png_bytes: bytes, max_dimension: int = PADDLE_MAX_DIMENSION) -> bytes:
    """Shrinks an image so neither side exceeds max_dimension, preserving aspect
    ratio. Never upscales. No-op (returns the input unchanged) if already small
    enough, to avoid a pointless re-encode."""
    with Image.open(BytesIO(png_bytes)) as image:
        width, height = image.size
        if max(width, height) <= max_dimension:
            return png_bytes

        scale = max_dimension / max(width, height)
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        resized = image.resize(new_size, Image.LANCZOS)
        buf = BytesIO()
        resized.save(buf, format="PNG")
        return buf.getvalue()
