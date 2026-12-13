import base64
import binascii
import logging
import os
import threading
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError

from ocr_host.prepare_model import patch_model_for_device, select_device, select_dtype

logger = logging.getLogger(__name__)

MODEL_ID = os.getenv("UNLIMITED_OCR_REPO_ID", "baidu/Unlimited-OCR-2")
MODEL_REVISION = os.getenv(
    "UNLIMITED_OCR_REVISION",
    "cb16b920ec2249c4b280f3aa67942e00b5099122",
)
MAX_BATCH_PAGES = max(1, int(os.getenv("UNLIMITED_OCR_MAX_BATCH_PAGES", "10")))
MAX_TOKENS_PER_PAGE = max(1, int(os.getenv("UNLIMITED_OCR_MAX_TOKENS_PER_PAGE", "8000")))


def _load_runtime():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    device = select_device(torch, os.getenv("UNLIMITED_OCR_DEVICE", "auto"))
    dtype = select_dtype(torch, device, os.getenv("UNLIMITED_OCR_DTYPE", "auto"))
    cache_dir = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface"))
    model_dir = Path(cache_dir) / "project-hosted" / MODEL_REVISION
    snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=str(cache_dir),
        local_dir=str(model_dir),
    )
    patch_model_for_device(model_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=True,
        local_files_only=True,
    )
    model = AutoModel.from_pretrained(
        model_dir,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=dtype,
        local_files_only=True,
    ).eval().to(device)
    return {"model": model, "tokenizer": tokenizer, "device": device}


def _decode_image(part: dict) -> Image.Image:
    image_url = part.get("image_url")
    data_url = image_url.get("url") if isinstance(image_url, dict) else None
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        raise HTTPException(status_code=400, detail="OCR server accepts only base64 image data URLs")
    header, separator, encoded = data_url.partition(",")
    if not separator or ";base64" not in header:
        raise HTTPException(status_code=400, detail="Image URL must contain base64-encoded data")
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
        with Image.open(BytesIO(image_bytes)) as image:
            return image.convert("RGB")
    except (binascii.Error, UnidentifiedImageError, OSError) as ex:
        raise HTTPException(status_code=400, detail="Invalid image data in OCR request") from ex


def _request_content(request: dict) -> tuple[list[Image.Image], str]:
    try:
        parts = request["messages"][-1]["content"]
    except (KeyError, IndexError, TypeError) as ex:
        raise HTTPException(status_code=400, detail="Expected a user message with image content") from ex
    if not isinstance(parts, list):
        raise HTTPException(status_code=400, detail="Message content must be a list")

    images = []
    text = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "image_url":
            images.append(_decode_image(part))
        elif part.get("type") == "text" and isinstance(part.get("text"), str):
            text.append(part["text"])
    if not images:
        raise HTTPException(status_code=400, detail="At least one page image is required")
    if len(images) > MAX_BATCH_PAGES:
        raise HTTPException(
            status_code=413,
            detail=f"Batch has {len(images)} pages; configured limit is {MAX_BATCH_PAGES}",
        )
    return images, "\n".join(text)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.runtime = _load_runtime()
    app.state.inference_lock = threading.Lock()
    yield


app = FastAPI(title="Project-hosted Unlimited-OCR", lifespan=lifespan)


@app.get("/health")
def health():
    runtime = getattr(app.state, "runtime", None)
    return {
        "status": "ready" if runtime else "loading",
        "device": runtime["device"] if runtime else None,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
    }


@app.post("/v1/chat/completions")
def chat_completions(request: dict):
    runtime = getattr(app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="OCR model is not loaded")
    images, prompt = _request_content(request)
    max_tokens = request.get("max_tokens", MAX_TOKENS_PER_PAGE * len(images))
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise HTTPException(status_code=400, detail="max_tokens must be a positive integer")
    max_tokens = min(max_tokens, MAX_TOKENS_PER_PAGE * len(images))

    image_config = request.get("images_config")
    crop_mode = (
        image_config.get("crop_mode")
        if len(images) == 1 and isinstance(image_config, dict)
        else None
    )
    if crop_mode is None:
        crop_mode = len(images) == 1

    try:
        with app.state.inference_lock:
            result = runtime["model"].infer(
                runtime["tokenizer"],
                prompt=prompt,
                image_file=images,
                crop_mode=crop_mode,
                max_new_tokens=max_tokens,
                no_repeat_ngram_size=35,
                ngram_window=1024 if len(images) > 1 else 128,
                eval_mode=True,
                return_dict=True,
            )
        if not isinstance(result, dict) or not isinstance(result.get("text"), str):
            raise RuntimeError("Unlimited-OCR returned an unexpected inference result")
    except Exception as ex:
        logger.exception("Unlimited-OCR inference failed")
        raise HTTPException(status_code=500, detail="Unlimited-OCR inference failed") from ex

    return {
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result["text"]},
            "finish_reason": result.get("finish_reason", "stop"),
        }],
        "model": MODEL_ID,
    }
