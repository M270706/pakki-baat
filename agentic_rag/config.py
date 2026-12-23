"""All tunable settings in one place. Values can be overridden in .env."""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name, default))


@dataclass
class Settings:
    llm_provider: str = _env("LLM_PROVIDER", "auto")  # auto | groq | ollama | offline
    groq_api_key: str = _env("GROQ_API_KEY", "")
    groq_model: str = _env("GROQ_MODEL", "openai/gpt-oss-20b")
    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = _env("OLLAMA_MODEL", "llama3.2:3b")
    embedding_model: str = _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    # Leave RERANKER_MODEL empty in .env to switch reranking off.
    reranker_model: str = _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5            # chunks passed to the grader
    candidates: int = 20      # chunks each retriever contributes before fusion
    overview_chunks: int = 10 # sections read for a whole-document overview
    max_retrievals: int = 2   # first search + one rewritten search
    max_generations: int = 2  # first answer + one regeneration
