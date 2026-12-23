"""One simple class that the app, the command line and the evaluation all use."""
import logging
import re
import time
from dataclasses import dataclass

from .config import Settings
from .graph import build_graph
from .llm import OfflineBrain, load_brain
from .loaders import Page, load_bytes, load_folder
from .retriever import Chunk, HybridRetriever, load_embedder, split_pages

log = logging.getLogger(__name__)


@dataclass
class Result:
    answer: str
    sources: list[tuple[int, Chunk]]  # (number used in the answer, chunk)
    trace: list[str]
    seconds: float
    mode: str


def cited_sources(answer: str, chunks: list[Chunk]) -> list[tuple[int, Chunk]]:
    """Chunks the answer cites. If it cites none, return all chunks it was given."""
    numbers = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer)
               for n in re.findall(r"\d+", group)}
    numbered = list(enumerate(chunks, start=1))
    return [(n, c) for n, c in numbered if n in numbers] or numbered


class Assistant:
    def __init__(self, settings: Settings | None = None, embedder="auto", brain=None):
        self.settings = settings or Settings()
        if embedder == "auto":
            embedder = load_embedder(self.settings.embedding_model)
        self.retriever = HybridRetriever(embedder, self.settings.candidates)
        self.brain = brain or load_brain(self.settings)

    def _add(self, pages: list[Page]) -> int:
        return self.retriever.add(split_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap))

    def add_folder(self, folder) -> int:
        return self._add(load_folder(folder))

    def add_file(self, data: bytes, name: str) -> int:
        return self._add(load_bytes(data, name))

    def ask(self, question: str) -> Result:
        start = time.perf_counter()
        brain, notes = self.brain, []
        try:
            state = build_graph(self.retriever, brain, self.settings).invoke({"question": question.strip()})
        except Exception as exc:
            if isinstance(brain, OfflineBrain):
                raise
            # Bad key, rate limit or no internet: answer offline instead of crashing.
            log.warning("LLM call failed: %s", exc)
            notes = [f"{brain.name} failed ({type(exc).__name__}), switched to offline mode"]
            brain = OfflineBrain()
            state = build_graph(self.retriever, brain, self.settings).invoke({"question": question.strip()})
        return Result(state["answer"], cited_sources(state["answer"], state["chunks"]),
                      notes + state["trace"], time.perf_counter() - start, brain.name)
