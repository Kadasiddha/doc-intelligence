import json
import logging
import os
import time
from typing import Any

import httpx
from dotenv import load_dotenv
from ollama import Client, ResponseError

load_dotenv()

logger = logging.getLogger(__name__)

RETRYABLE_ERRORS = (httpx.ConnectError, httpx.TimeoutException, ResponseError)


class OllamaService:
    def __init__(self):
        self.model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
        self.host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.client = Client(host=self.host)

    def embed_text(self, text: str) -> list[float]:
        response = self.client.embed(model=self.embedding_model, input=text)
        return response.embeddings[0]

    def _chat_with_retry(self, max_retries: int = 2, **kwargs):
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                return self.client.chat(**kwargs)
            except RETRYABLE_ERRORS as ex:
                last_error = ex
                if attempt < max_retries:
                    wait_seconds = 2 ** attempt
                    logger.warning(
                        "Ollama call failed (attempt %d/%d): %s. Retrying in %ds.",
                        attempt + 1, max_retries + 1, ex, wait_seconds
                    )
                    time.sleep(wait_seconds)

        raise RuntimeError(
            f"Ollama call failed after {max_retries + 1} attempts: {last_error}"
        ) from last_error

    def _load_grounded_chat_prompt(self):
        with open("app/Prompts/grounded_chat_qa.txt", "r") as file:
            return file.read()

    def _load_table_structuring_prompt(self):
        with open("app/Prompts/table_structuring.txt", "r") as file:
            return file.read()

    def _load_document_classification_prompt(self):
        with open("app/Prompts/document_classification.txt", "r") as file:
            return file.read()

    def answer_grounded_question(
        self,
        question: str,
        snippets: list[dict[str, Any]],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        prompt = self._load_grounded_chat_prompt()
        snippet_text = "\n\n".join(
            f"[{s['citation_number']}] ({s['document_name']}, page {s['page_number']}):\n{s['text']}"
            for s in snippets
        )
        history_text = "\n".join(
            f"{turn['role'].capitalize()}: {turn['content']}" for turn in (history or [])
        ) or "(none — this is the first question)"

        final_prompt = f"""
            {prompt}

            Conversation so far:
            {history_text}

            Question:
            {question}

            Excerpts:
            {snippet_text}
            """

        response = self._chat_with_retry(
            model=self.model,
            options={"temperature": 0, "num_predict": 1024, "num_ctx": 8192},
            messages=[
                {
                    "role": "user",
                    "content": final_prompt
                }
            ]
        )

        return response.message.content.strip()

    def structure_table(self, table_text: str) -> list | None:
        prompt = self._load_table_structuring_prompt().replace("{table_text}", table_text)

        response = self._chat_with_retry(
            model=self.model,
            options={"temperature": 0, "num_predict": 1024, "num_ctx": 8192},
            format="json",
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.message.content.strip().replace("```json", "").replace("```", "").strip()

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as ex:
            logger.warning("Malformed JSON from table-structuring call: %s", ex)
            return None

        if isinstance(parsed, dict):
            parsed = [parsed]
        return parsed

    def classify_document(self, document_text: str) -> str | None:
        prompt = self._load_document_classification_prompt().replace(
            "{document_text}", document_text[:4000]
        )

        try:
            response = self._chat_with_retry(
                model=self.model,
                options={"temperature": 0, "num_predict": 16, "num_ctx": 4096},
                messages=[{"role": "user", "content": prompt}],
            )
        except RuntimeError:
            logger.warning("Document classification call failed; leaving document_type unset.")
            return None

        label = response.message.content.strip().strip('"').lower()
        return label or None
