import os
from typing import Any

import httpx

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
TIMEOUT = httpx.Timeout(15.0, connect=5.0)
# /ask waits on a synchronous LLM call (tens of seconds even with a fast
# non-thinking model) -- the default TIMEOUT above would cut it off mid-answer.
ASK_TIMEOUT = httpx.Timeout(300.0, connect=5.0)


class ApiError(Exception):
    def __init__(self, detail: str, status_code: int | None = None):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def _request(method: str, path: str, timeout: httpx.Timeout = TIMEOUT, **kwargs) -> Any:
    try:
        with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
            response = client.request(method, path, **kwargs)
    except httpx.ConnectError as ex:
        raise ApiError(f"Cannot reach the API at {API_BASE_URL}. Is it running?") from ex
    except httpx.TimeoutException as ex:
        raise ApiError(f"Request to {path} timed out.") from ex

    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(detail, response.status_code)

    return response.json() if response.content else None


def upload_document(filename: str, content: bytes, content_type: str) -> dict:
    """POST /documents. 409 = duplicate file, 415 = unsupported type."""
    return _request(
        "POST", "/documents", files={"file": (filename, content, content_type)}
    )


def list_documents() -> list[dict]:
    return _request("GET", "/documents")


def get_document(document_id: str) -> dict:
    """404 if the document doesn't exist."""
    return _request("GET", f"/documents/{document_id}")


def create_pages(document_id: str, password: str | None = None) -> dict:
    """Synchronous. 400 = password required/incorrect, 415 = unsupported type, 404 = not found."""
    body = {"password": password} if password else None
    return _request("POST", f"/documents/{document_id}/pages", json=body)


def get_pages(document_id: str) -> list[dict]:
    """404 if no pages exist yet."""
    return _request("GET", f"/documents/{document_id}/pages")


def get_page_image(document_id: str, page_number: int) -> bytes:
    """404 if the page or its image doesn't exist (e.g. an Excel-derived page)."""
    try:
        with httpx.Client(base_url=API_BASE_URL, timeout=TIMEOUT) as client:
            response = client.get(f"/documents/{document_id}/pages/{page_number}/image")
    except httpx.ConnectError as ex:
        raise ApiError(f"Cannot reach the API at {API_BASE_URL}. Is it running?") from ex
    except httpx.TimeoutException as ex:
        raise ApiError(f"Request timed out.") from ex

    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(detail, response.status_code)

    return response.content


def start_markdown_extraction(document_id: str) -> dict:
    """202 Accepted. 409 = already in progress, 404 = no pages yet."""
    return _request("POST", f"/documents/{document_id}/markdown")


def start_table_extraction(document_id: str) -> dict:
    """202 Accepted. 409 = already in progress, 400 = markdown not extracted yet, 404 = not found."""
    return _request("POST", f"/documents/{document_id}/tables")


def get_tables(document_id: str) -> list[dict]:
    """404 if no tables have been extracted yet."""
    return _request("GET", f"/documents/{document_id}/tables")


def export_tables(document_id: str, format: str = "csv") -> bytes:
    """Returns raw file bytes (csv or json) for a download button."""
    try:
        with httpx.Client(base_url=API_BASE_URL, timeout=TIMEOUT) as client:
            response = client.get(
                f"/documents/{document_id}/tables/export", params={"format": format}
            )
    except httpx.ConnectError as ex:
        raise ApiError(f"Cannot reach the API at {API_BASE_URL}. Is it running?") from ex
    except httpx.TimeoutException as ex:
        raise ApiError("Request timed out.") from ex

    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(detail, response.status_code)

    return response.content


def search(query: str, document_type: str | None = None, top_k: int = 20) -> list[dict]:
    """GET /search. 400 = empty query."""
    params: dict[str, Any] = {"q": query, "top_k": top_k}
    if document_type:
        params["document_type"] = document_type
    return _request("GET", "/search", params=params)


def ask(
    question: str,
    document_ids: list[str],
    history: list[dict] | None = None,
) -> dict:
    """POST /ask. 400 = empty question / no sources selected."""
    payload: dict[str, Any] = {"question": question, "document_ids": document_ids}
    if history:
        payload["history"] = history
    return _request("POST", "/ask", timeout=ASK_TIMEOUT, json=payload)
