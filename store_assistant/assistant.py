"""One simple class that the app, the command line and the evaluation all use."""
import logging
import re
import time
from dataclasses import dataclass, field

from .agent import build_agent
from .config import Settings
from .llm import RateLimited, load_brain
from .loaders import load_bytes, load_folder
from .offline import NOT_FOUND, OfflineBrain, small_talk
from .retriever import Chunk, HybridRetriever, load_embedder, load_reranker, split_pages
from .store import Store
from .tools import Toolbox, ToolResult

log = logging.getLogger(__name__)


@dataclass
class Result:
    question: str
    answer: str
    results: list[ToolResult] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    seconds: float = 0.0
    mode: str = ""

    @property
    def tools(self) -> list[str]:
        return [r.name for r in self.results]

    @property
    def sources(self) -> list[tuple[int, Chunk]]:
        """Help passages that the answer cites."""
        cited = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", self.answer) for n in re.findall(r"\d+", group)}
        return [(n, c) for r in self.results for n, c in r.chunks if n in cited]

    @property
    def proposal(self) -> dict | None:
        """The latest change waiting for confirmation, if the answer went through."""
        found = [r.proposal for r in self.results if r.proposal]
        return found[-1] if found and self.answer != NOT_FOUND else None


class Assistant:
    def __init__(self, settings: Settings | None = None, embedder="auto", reranker="auto", brain=None):
        self.settings = settings or Settings()
        if embedder == "auto":
            embedder = load_embedder(self.settings.embedding_model)
        if reranker == "auto":
            reranker = load_reranker(self.settings.reranker_model) if embedder else None
        self.store = Store(self.settings.database)
        self.retriever = HybridRetriever(embedder, self.settings.candidates, reranker)
        self._index(load_folder(self.settings.help_docs))
        self.toolbox = Toolbox(self.store, self.retriever, self.settings.top_k)
        self.brain = brain or load_brain(self.settings)

    def _index(self, pages) -> int:
        return self.retriever.add(split_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap))

    def add_help_file(self, data: bytes, name: str) -> int:
        return self._index(load_bytes(data, name))

    def ask(self, question: str, history: list[Result] | None = None) -> Result:
        """Answer a question. Pass earlier Results as history so follow-ups work."""
        question, start = question.strip(), time.perf_counter()
        if reply := small_talk(question):
            return Result(question, reply, trace=["Small talk: no tools needed"], mode=self.brain.name)
        inputs, notes, brain = {"question": question, "history": history or []}, [], self.brain
        try:
            state = build_agent(self.toolbox, brain, self.settings).invoke(inputs)
        except Exception as exc:
            if isinstance(brain, OfflineBrain):
                raise
            # Bad key, rate limit or no internet: use the offline rules instead of crashing.
            log.warning("LLM call failed: %s", exc)
            reason = str(exc) if isinstance(exc, RateLimited) else f"{brain.name} failed ({type(exc).__name__})"
            notes, brain = [f"{reason}. Used offline mode instead"], OfflineBrain()
            state = build_agent(self.toolbox, brain, self.settings).invoke(inputs)
        return Result(question, state["answer"], state.get("results", []), notes + state["trace"],
                      time.perf_counter() - start, brain.name)
