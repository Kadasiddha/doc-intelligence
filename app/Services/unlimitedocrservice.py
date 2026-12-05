"""Client for a separately hosted Baidu Unlimited-OCR SGLang endpoint.

The model is deliberately not installed in the API container: it needs a
CUDA-capable GPU and a distinct serving stack. Configure UNLIMITED_OCR_URL to
opt in; otherwise the existing local PaddleOCR path is used.
"""

import base64
import os
import re

import httpx


_PAGE_RE = re.compile(r"<\s*/?\s*PAGE\s*\d*\s*>", re.IGNORECASE)
_BLOCK_RE = re.compile(
    r"<\s*BLOCK\s*>\s*([a-zA-Z_]+)(.*?)<\s*FORK\s*>(.*?)"
    r"(?=<\s*BLOCK\s*>|$)", re.IGNORECASE | re.DOTALL
)
_LEVEL_RE = re.compile(r"<\s*/?\s*LEVEL\s*(\d*)\s*[>}]?", re.IGNORECASE)
_NOISE_RE = re.compile(
    r"<[|｜]/?[a-zA-Z_]+[|｜]>|<image>|<\s*/?\s*(?:BLOCK|FORK|MERGE)\s*>",
    re.IGNORECASE,
)


def _page_markdown(raw_page: str) -> str:
    """Convert Unlimited-OCR layout blocks into searchable Markdown."""
    blocks = list(_BLOCK_RE.finditer(raw_page))
    if not blocks:
        return _NOISE_RE.sub("", raw_page).strip()

    rendered = []
    for block in blocks:
        label = block.group(1).lower()
        metadata = block.group(2)
        content = _NOISE_RE.sub("", block.group(3)).strip()
        if not content or content.lower() in {"[non-text]", "[unreadable]", "[image]"}:
            continue
        base_label = label.removeprefix("cross_").removeprefix("append_")
        if base_label == "title":
            level_match = _LEVEL_RE.search(metadata)
            level = max(1, int(level_match.group(1) or 1)) if level_match else 1
            rendered.append(f"{'#' * min(level, 6)} {content}")
        elif base_label == "table":
            rendered.append(content)
        elif base_label in {"image", "figure", "picture", "chart", "seal", "img"}:
            if label.endswith("caption") or content:
                rendered.append(content)
        else:
            rendered.append(content)
    return "\n\n".join(rendered).strip()


def _convert_document(raw: str, expected_pages: int) -> list[str]:
    raw = raw.strip()
    if raw.startswith("```markdown"):
        raw = raw[len("```markdown"):].strip()
    if raw.endswith("```"):
        raw = raw[:-3].strip()
    pages = _PAGE_RE.split(raw)
    if pages and not pages[0].strip():
        pages = pages[1:]
    if len(pages) != expected_pages:
        raise RuntimeError(
            f"Unlimited-OCR returned {len(pages)} page sections for {expected_pages} input pages"
        )
    return [_page_markdown(page) for page in pages]


class UnlimitedOCRService:
    def __init__(self):
        self.url = os.getenv("UNLIMITED_OCR_URL", "").rstrip("/")
        self.model = os.getenv("UNLIMITED_OCR_MODEL", "Unlimited-OCR-2")
        self.api_key = os.getenv("UNLIMITED_OCR_API_KEY")
        self.timeout = float(os.getenv("UNLIMITED_OCR_TIMEOUT", "600"))

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def extract_pages(self, page_pngs: list[bytes]) -> list[str]:
        if not self.enabled:
            raise RuntimeError("UNLIMITED_OCR_URL is not configured")
        if not page_pngs:
            return []

        batch_size = max(1, int(os.getenv("UNLIMITED_OCR_BATCH_PAGES", "10")))
        results = []
        for start in range(0, len(page_pngs), batch_size):
            results.extend(self._extract_batch(page_pngs[start:start + batch_size]))
        return results

    def _extract_batch(self, page_pngs: list[bytes]) -> list[str]:
        content = []
        for png in page_pngs:
            encoded = base64.b64encode(png).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            })
        content.append({
            "type": "text",
            "text": "<PAGE><image>" * len(page_pngs) + "Multi page parsing.",
        })
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 8000 * len(page_pngs),
            "temperature": 0,
            "skip_special_tokens": False,
            "images_config": {"crop_mode": True},
            "custom_params": {
                "ngram_size": 35,
                "window_size": 1024 if len(page_pngs) > 1 else 128,
                "page_token_id": 128827,
                "eos_token_id": 1,
                "max_page_tokens": 20000,
            },
        }
        # SGLang's processor serialization is version-specific. Let the serving
        # environment provide the exact value produced by its helper instead
        # of sending a guessed processor name that the server would reject.
        processor = os.getenv("UNLIMITED_OCR_LOGIT_PROCESSOR")
        if processor:
            payload["custom_logit_processor"] = processor
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        with httpx.Client(timeout=self.timeout, trust_env=False) as client:
            response = client.post(
                f"{self.url}/v1/chat/completions", json=payload, headers=headers
            )
            response.raise_for_status()
        try:
            output = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as ex:
            raise RuntimeError("Unlimited-OCR returned an unexpected response") from ex
        if not isinstance(output, str):
            raise RuntimeError("Unlimited-OCR response content was not text")

        return _convert_document(output, len(page_pngs))
