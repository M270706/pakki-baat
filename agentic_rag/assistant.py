"""One simple class that the app, the command line and the evaluation all use."""
import logging
import re
import time
from dataclasses import dataclass, field

from .config import Settings
from .graph import build_graph
from .llm import OfflineBrain, load_brain
from .loaders import Page, load_bytes, load_folder
from .retriever import Chunk, HybridRetriever, load_embedder, load_reranker, split_pages

log = logging.getLogger(__name__)


@dataclass
class Result:
    question: str                     # the full question, after resolving words like "it"
    answer: str
    sources: list[tuple[int, Chunk]]  # (number used in the answer, chunk)
    trace: list[str]
    seconds: float
    mode: str
    chunks: list[Chunk] = field(default_factory=list)  # everything the answer was written from


def cited_sources(answer: str, chunks: list[Chunk]) -> list[tuple[int, Chunk]]:
    """Chunks the answer cites. If it cites none, return all chunks it was given."""
    numbers = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer)
               for n in re.findall(r"\d+", group)}
    numbered = list(enumerate(chunks, start=1))
    return [(n, c) for n, c in numbered if n in numbers] or numbered


class Assistant:
    def __init__(self, settings: Settings | None = None, embedder="auto", brain=None, reranker="auto"):
        self.settings = settings or Settings()
        if embedder == "auto":
            embedder = load_embedder(self.settings.embedding_model)
        if reranker == "auto":
            reranker = load_reranker(self.settings.reranker_model) if embedder else None
        self.retriever = HybridRetriever(embedder, self.settings.candidates, reranker)
        self.brain = brain or load_brain(self.settings)
        self.texts: dict[str, str] = {}  # full text of each file, used to read question papers

    @property
    def files(self) -> list[str]:
        return sorted(self.texts)

    def _add(self, pages: list[Page]) -> int:
        for name in dict.fromkeys(p.source for p in pages):
            self.texts[name] = "\n".join(p.text for p in pages if p.source == name)
        return self.retriever.add(split_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap))

    def add_folder(self, folder) -> int:
        return self._add(load_folder(folder))

    def add_file(self, data: bytes, name: str) -> int:
        return self._add(load_bytes(data, name))

    def _with_fallback(self, work):
        """Run work(brain). If the LLM fails, run it again offline instead of crashing."""
        try:
            return work(self.brain), self.brain.name, []
        except Exception as exc:
            if isinstance(self.brain, OfflineBrain):
                raise
            # Bad key, rate limit or no internet.
            log.warning("LLM call failed: %s", exc)
            note = f"{self.brain.name} failed ({type(exc).__name__}), switched to offline mode"
            return work(OfflineBrain()), OfflineBrain.name, [note]

    def ask(self, question: str, history: list[Result] | None = None, sources: list[str] | None = None) -> Result:
        """Answer a question. Pass earlier Results as history so follow-ups work."""
        start = time.perf_counter()
        inputs = {"asked": question.strip(), "history": history or [], "sources": sources or []}
        state, mode, notes = self._with_fallback(
            lambda brain: build_graph(self.retriever, brain, self.settings).invoke(inputs))
        chunks = state["chunks"]
        return Result(state["question"], state["answer"], cited_sources(state["answer"], chunks),
                      notes + state.get("trace", []), time.perf_counter() - start, mode, chunks)

    def find_questions(self, paper: str) -> list[str]:
        """List the questions in an uploaded question paper."""
        return self._with_fallback(lambda brain: brain.extract_questions(self.texts[paper]))[0]
