"""The agent as a LangGraph state machine.

think -> act -> think ... -> check -> END
  ^       |                    |
  +-------+                    +-> think again (once) if the answer isn't supported
"""
import json
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .offline import NOT_FOUND
from .tools import ToolResult, Toolbox

CORRECTION = ("Your last answer contained something the tool results don't support. "
              "Write it again using only facts from the tool results.")


class AgentState(TypedDict, total=False):
    question: str
    history: list[Any]         # earlier Results, oldest first
    results: list[ToolResult]  # everything the tools have returned
    calls: list[Any]           # tools the model wants next
    rounds: int                # times tools have been used
    answer: str
    answers: int               # times an answer has been written
    supported: bool
    trace: list[str]           # readable log, shown in the app


def build_agent(toolbox: Toolbox, brain, settings: Settings):
    def think(state: AgentState) -> dict:
        retry = state.get("answers", 0) > 0
        results = state.get("results", [])
        # After a rejected answer the model may only use tools if it never used any.
        allow_tools = state.get("rounds", 0) < settings.max_tool_rounds and (not retry or not results)
        decision = brain.decide(state["question"], state.get("history", []), results, allow_tools,
                                CORRECTION if retry and results else "")
        if decision.calls:
            return {"calls": decision.calls}
        return {"calls": [], "answer": decision.answer or NOT_FOUND, "answers": state.get("answers", 0) + 1}

    def act(state: AgentState) -> dict:
        results, trace = list(state.get("results", [])), list(state.get("trace", []))
        for call in state["calls"]:
            if any(r.name == call.name and r.args == call.args for r in results):
                trace.append(f"Skipped a repeated call to {call.name}")
                continue
            citation = 1 + sum(len(r.chunks) for r in results)
            result = toolbox.run(call.name, call.args, citation)
            results.append(result)
            args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in call.args.items())
            trace.append(f"Used {call.name}({args})" + (f": {result.data['error']}" if "error" in result.data else ""))
        return {"results": results, "trace": trace, "rounds": state.get("rounds", 0) + 1}

    def check(state: AgentState) -> dict:
        results, answer, trace = state.get("results", []), state["answer"], state.get("trace", [])
        if NOT_FOUND in answer:
            return {"supported": True, "answer": NOT_FOUND, "trace": trace + ["No answer in the store data or help docs"]}
        if results:
            supported = brain.is_supported(state["question"], answer, results)
        else:  # no tool was used, so the answer must not state any figures
            supported = not any(ch.isdigit() for ch in answer)
        verdict = "matches the tool results" if supported else "not supported by the tool results"
        return {"supported": supported, "trace": trace + [f"Checked the answer: {verdict}"]}

    def give_up(state: AgentState) -> dict:
        return {"answer": NOT_FOUND, "trace": state["trace"] + ["Stopped: no reliable answer"]}

    def after_check(state: AgentState) -> str:
        if state["supported"]:
            return END
        return "think" if state["answers"] < settings.max_answers else "give_up"

    graph = StateGraph(AgentState)
    for node in (think, act, check, give_up):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "think")
    graph.add_conditional_edges("think", lambda s: "act" if s["calls"] else "check", ["act", "check"])
    graph.add_edge("act", "think")
    graph.add_conditional_edges("check", after_check, ["think", "give_up", END])
    graph.add_edge("give_up", END)
    return graph.compile()
