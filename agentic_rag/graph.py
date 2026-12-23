"""The agent: a LangGraph state machine that checks and corrects its own work.

route -> retrieve -> grade -> generate -> check -> END
            ^          |          ^          |
            +- rewrite-+          +----------+   (each loop is capped)
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .llm import GREETING, NO_ANSWER, is_greeting
from .retriever import Chunk


class AgentState(TypedDict, total=False):
    question: str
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

    def greet(state):
        return {"answer": GREETING, "chunks": [], "trace": log(state, "Greeting: no search needed")}

    def retrieve(state):
        query = state.get("query") or state["question"]
        found = retriever.search(query, settings.top_k)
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
        answer = brain.generate(state["question"], state["chunks"], strict=attempt > 1)
        return {"answer": answer, "generations": attempt,
                "trace": log(state, f"Generated answer (attempt {attempt})")}

    def check(state):
        if NO_ANSWER in state["answer"]:
            return {"grounded": True, "answer": NO_ANSWER, "chunks": [],
                    "trace": log(state, "The passages did not contain the answer")}
        grounded = brain.is_grounded(state["answer"], state["chunks"])
        verdict = "supported by the sources" if grounded else "not fully supported"
        return {"grounded": grounded, "trace": log(state, f"Checked answer: {verdict}")}

    def refuse(state):
        return {"answer": NO_ANSWER, "chunks": [], "trace": log(state, "Stopped: no reliable answer found")}

    def after_grade(state):
        if state["chunks"]:
            return "generate"
        return "rewrite" if len(state["queries"]) < settings.max_retrievals else "refuse"

    def after_check(state):
        if state["grounded"]:
            return END
        return "generate" if state["generations"] < settings.max_generations else "refuse"

    graph = StateGraph(AgentState)
    for node in (greet, retrieve, grade, rewrite, generate, check, refuse):
        graph.add_node(node.__name__, node)
    graph.add_conditional_edges(START, lambda s: "greet" if is_greeting(s["question"]) else "retrieve",
                                ["greet", "retrieve"])
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "refuse"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "check")
    graph.add_conditional_edges("check", after_check, ["generate", "refuse", END])
    graph.add_edge("greet", END)
    graph.add_edge("refuse", END)
    return graph.compile()
