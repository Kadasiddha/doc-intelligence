FROM python:3.12-slim

WORKDIR /app

# PaddleOCR needs these for image I/O (libgl/glib) that it would otherwise
# pull in at the OS level; no OCR engine package itself is needed here --
# PaddleOCR/PaddlePaddle are pure Python wheels from requirements.txt.
# libgomp1 (OpenMP runtime) is required by paddlepaddle's compiled kernels --
# missing it is a commonly-cited factor in PaddlePaddle ARM64 segfaults.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# --default-timeout raised: paddlepaddle's wheel is 100MB+ and can exceed
# pip's default 15s read timeout on a slow chunk.
RUN pip install --no-cache-dir --default-timeout=180 -r requirements.txt

COPY app ./app

# PaddleOCR downloads its model weights on first use (not at build time) --
# the first real request after container start will be slow while models
# are fetched into appuser's home/cache. Consider baking a `paddleocr --help`
# or a warm-up inference call into the image build if cold-start latency
# matters in your deployment.
RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
