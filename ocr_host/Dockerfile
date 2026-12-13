FROM python:3.10-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=180 -r requirements.txt

COPY . ./ocr_host

ENV HF_HOME=/models
EXPOSE 10000

CMD ["uvicorn", "ocr_host.server:app", "--host", "0.0.0.0", "--port", "10000", "--workers", "1"]
