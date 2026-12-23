"""The agent: a LangGraph state machine that checks and corrects its own work.

understand -> retrieve -> grade -> generate -> check -> END
    |            ^          |          ^          |
    |            +- rewrite-+          +----------+     (each loop is capped)
    +-> reply (small talk, file list) -> END
    +-> generate (summary, one page, quiz, or a new version of the last answer)
"""
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import intents
from .config import Settings
from .llm import NEEDS_LLM, NO_ANSWER
from .overview import files_for_overview, named_files, sample
from .retriever import Chunk


class AgentState(TypedDict, total=False):
    asked: str             # exactly what the user typed
    question: str          # the same question, made complete using the chat history
    history: list[Any]     # earlier Results, oldest first
    previous: str          # the answer a "make it shorter" style request refers to
    sources: list[str]     # search only these files; empty means all
    task: str              # answer | overview | quiz | restyle | reply
    query: str             # current search text; changes after a rewrite
    queries: list[str]     # every query tried so far
    chunks: list[Chunk]
    answer: str
    generations: int
    grounded: bool
    trace: list[str]       # readable log of each decision, shown in the app


def build_graph(retriever, brain, settings: Settings):
    def log(state: AgentState, message: str) -> list[str]:
        return state.get("trace", []) + [message]

    def all_sources() -> list[str]:
        return list(dict.fromkeys(c.source for c in retriever.chunks))

    def pick(files: list[str]) -> tuple[list[Chunk], str]:
        pool = [c for c in retriever.chunks if c.source in files]
        found = sample(pool, settings.overview_chunks)
        return found, f"{', '.join(files)}: read {len(found)} of {len(pool)} sections"

    def understand(state):
        """Decide what kind of request this is and collect what it needs."""
        question = state["asked"]
        answered = [r for r in state.get("history", []) if r.chunks]
        previous = answered[-1] if answered else None
        files = all_sources()

        def reply(text, note):
            return {"task": "reply", "question": question, "answer": text, "chunks": [], "trace": log(state, note)}

        def use(task, chunks, note, about=question):
            return {"task": task, "question": about, "chunks": chunks, "trace": log(state, note)}

        if state.get("sources"):  # exam mode chooses the files, so always search them
            return {"task": "answer", "question": question, "trace": log(state, "Exam question")}

        if text := intents.small_talk(question):
            return reply(text, "Small talk: no search needed")
        if intents.asks_for_files(question):
            listing = "\n".join(f"- {name}" for name in files) or "None yet."
            return reply(f"You have {len(files)} file(s) loaded:\n\n{listing}", "Listed the loaded files")

        topic = intents.quiz_topic(question)
        if topic is not None:
            wanted = files_for_overview(topic, files) if topic else files
            if wanted:
                if not topic and previous and intents.needs_context(question):
                    return use("quiz", previous.chunks, "Quiz on the previous answer's sources")
                chunks, note = pick(wanted)
                return use("quiz", chunks, f"Quiz from {note}")
            chunks = retriever.search(topic, settings.top_k + 2)
            chunks = brain.grade(topic, chunks) if chunks else []
            if chunks:
                return use("quiz", chunks, f'Quiz on "{topic}": {len(chunks)} relevant chunks')
            return reply(NO_ANSWER, f'Quiz topic "{topic}" was not found')

        if previous and intents.is_restyle(question):
            return {**use("restyle", previous.chunks, "Follow-up: rewriting the previous answer", previous.question),
                    "previous": previous.answer}

        page = intents.page_request(question, files)
        if page:
            pool = named_files(question, files) or files
            chunks = [c for c in retriever.chunks if c.source in pool and c.location == f"page {page}"]
            if not chunks:
                return reply(f"I couldn't find a readable page {page} in the loaded files.", f"No page {page} found")
            return use("overview", chunks[: settings.overview_chunks], f"Read page {page}")

        wanted = files_for_overview(question, files)
        if wanted:
            chunks, note = pick(wanted)
            return use("overview", chunks, f"Overview of {note}")

        update = {"task": "answer", "question": question, "sources": named_files(question, files)}
        if previous and intents.needs_context(question):
            update["question"] = brain.contextualise(question, answered[-3:])
            update["trace"] = log(state, f'Follow-up understood as "{update["question"]}"')
        return update

    def retrieve(state):
        query = state.get("query") or state["question"]
        found = retriever.search(query, settings.top_k, sources=state.get("sources"))
        return {"query": query, "queries": state.get("queries", []) + [query], "chunks": found,
                "trace": log(state, f'Searched for "{query}": {len(found)} chunks')}

    def grade(state):
        found = state["chunks"]
        kept = brain.grade(state["question"], found) if found else []
        return {"chunks": kept, "trace": log(state, f"Graded chunks: {len(kept)} of {len(found)} relevant")}

    def rewrite(state):
        query = brain.rewrite(state["question"], state["queries"])
        return {"query": query, "trace": log(state, f'Rewrote the query to "{query}"')}

    def generate(state):
        attempt = state.get("generations", 0) + 1
        task, chunks, strict = state["task"], state["chunks"], attempt > 1
        if task == "overview":
            answer = brain.overview(state["asked"], chunks, strict)
        elif task == "quiz":
            answer = brain.quiz(state["asked"], intents.quiz_size(state["asked"]), chunks)
        elif task == "restyle":
            answer = brain.restyle(state["question"], state["asked"], state["previous"], chunks, strict)
        else:
            answer = brain.generate(state["question"], chunks, strict)
        return {"answer": answer, "generations": attempt,
                "trace": log(state, f"Generated {'quiz' if task == 'quiz' else 'answer'} (attempt {attempt})")}

    def check(state):
        if NO_ANSWER in state["answer"]:
            return {"grounded": True, "answer": NO_ANSWER, "chunks": [],
                    "trace": log(state, "The passages did not contain the answer")}
        if state["answer"] == NEEDS_LLM:
            return {"grounded": True, "chunks": [], "trace": log(state, "This request needs an LLM")}
        if state["task"] == "quiz":  # wrong options are meant to be wrong
            return {"grounded": True, "trace": log(state, "Quizzes are not fact-checked")}
        grounded = brain.is_grounded(state["answer"], state["chunks"])
        verdict = "supported by the sources" if grounded else "not fully supported"
        return {"grounded": grounded, "trace": log(state, f"Checked answer: {verdict}")}

    def refuse(state):
        return {"answer": NO_ANSWER, "chunks": [], "trace": log(state, "Stopped: no reliable answer found")}

    def after_understand(state):
        return {"reply": END, "answer": "retrieve"}.get(state["task"], "generate")

    def after_grade(state):
        if state["chunks"]:
            return "generate"
        return "rewrite" if len(state["queries"]) < settings.max_retrievals else "refuse"

    def after_check(state):
        if state["grounded"]:
            return END
        return "generate" if state["generations"] < settings.max_generations else "refuse"

    graph = StateGraph(AgentState)
    for node in (understand, retrieve, grade, rewrite, generate, check, refuse):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "understand")
    graph.add_conditional_edges("understand", after_understand, ["retrieve", "generate", END])
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "refuse"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "check")
    graph.add_conditional_edges("check", after_check, ["generate", "refuse", END])
    graph.add_edge("refuse", END)
    return graph.compile()
