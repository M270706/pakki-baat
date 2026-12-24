"""All settings in one place. Values can be overridden in .env."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name, default))


@dataclass
class Settings:
    llm_provider: str = _env("LLM_PROVIDER", "auto")  # auto | groq | ollama | offline
    groq_api_key: str = _env("GROQ_API_KEY", "")
    groq_model: str = _env("GROQ_MODEL", "openai/gpt-oss-20b")
    groq_check_model: str = _env("GROQ_CHECK_MODEL", "openai/gpt-oss-120b")  # checks each answer
    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = _env("OLLAMA_MODEL", "qwen3:4b")  # must support tool calling
    embedding_model: str = _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    # Leave RERANKER_MODEL empty in .env to switch reranking off.
    reranker_model: str = _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")

    database: Path = ROOT / "data" / "store.db"
    help_docs: Path = ROOT / "data" / "help_docs"
    chunk_size: int = 700
    chunk_overlap: int = 100
    candidates: int = 20     # chunks each search method contributes before merging
    top_k: int = 4           # help passages returned to the agent
    max_tool_rounds: int = 4  # times the agent may use tools for one question
    max_answers: int = 2     # first answer + one corrected answer
