"""Azure OpenAI clients for embeddings and chat. Kept small so another provider is easy to add."""

import logging
import time
from dataclasses import dataclass

from openai import APIError, AzureOpenAI, BadRequestError, RateLimitError

from app.config import Settings

logger = logging.getLogger(__name__)


class BlockedByFilter(Exception):
    """The content filter of Azure refused the message (it also looks for prompt injection)."""


def _client(settings: Settings) -> AzureOpenAI:
    if not settings.azure_openai_endpoint or not settings.azure_openai_api_key:
        raise RuntimeError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY must be set (see .env.example)")
    return AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        max_retries=3,
    )


class AzureEmbedder:
    def __init__(self, settings: Settings, batch_size: int = 64):
        self.client = _client(settings)
        self.deployment = settings.azure_openai_embedding_deployment
        self.dim = settings.embedding_dim
        self.batch_size = batch_size

    def _embed(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(5):
            try:
                res = self.client.embeddings.create(model=self.deployment, input=texts, dimensions=self.dim)
                return [item.embedding for item in res.data]
            except RateLimitError:
                wait = 2**attempt
                logger.warning("embedding rate limit, waiting %ss", wait)
                time.sleep(wait)
        raise RuntimeError("embedding failed after retries")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed(texts[i : i + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None


class AzureChat:
    def __init__(self, settings: Settings):
        self.client = _client(settings)
        self.deployment = settings.azure_openai_chat_deployment
        self.temperature = settings.temperature
        self.max_tokens = settings.max_answer_tokens

    def complete(self, messages: list[dict]) -> ChatResult:
        try:
            res = self.client.chat.completions.create(
                model=self.deployment,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except BadRequestError as e:
            if e.code == "content_filter":
                raise BlockedByFilter from e
            raise
        except APIError as e:
            logger.error("chat completion failed: %s", e)
            raise
        usage = res.usage
        return ChatResult(
            text=res.choices[0].message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )
