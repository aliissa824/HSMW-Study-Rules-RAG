"""All settings come from environment variables (or a .env file)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Postgres: document registry, chunks and query logs
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"

    # OpenSearch: BM25 + vector index
    opensearch_url: str = "http://localhost:9200"
    opensearch_index: str = "hsmw-chunks"

    # Azure OpenAI
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str = "gpt-4o-mini"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # Chunking
    chunk_max_words: int = 300
    chunk_overlap_words: int = 50

    # Retrieval
    top_k: int = 5
    candidate_multiplier: int = 4  # each retriever fetches top_k * this before fusion
    rrf_k: int = 60

    # Privacy: the text of questions and answers is only stored if you switch this on
    log_questions: bool = False

    # Generation
    temperature: float = 0.0
    max_answer_tokens: int = 700


@lru_cache
def get_settings() -> Settings:
    return Settings()
