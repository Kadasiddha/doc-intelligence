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
