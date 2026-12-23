"""Measure retrieval and answer behaviour: python eval/run_eval.py

Retrieval: did a chunk with the evidence phrase appear in the top k (Hit@k), and how high (MRR)?
Agent: did it answer answerable questions from the right file, and refuse the others?
"""
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_rag import Assistant  # noqa: E402
from agentic_rag.llm import NO_ANSWER  # noqa: E402


def flat(text: str) -> str:
    return " ".join(text.split()).lower()


def rank_of(evidence: str, chunks) -> int | None:
    return next((i for i, c in enumerate(chunks, 1) if flat(evidence) in flat(c.text)), None)


def main() -> None:
    questions = json.loads((ROOT / "eval/questions.json").read_text())
    answerable = [q for q in questions if q["source"]]
    unanswerable = [q for q in questions if not q["source"]]
    assistant = Assistant()
    count = assistant.add_folder(ROOT / "data/sample")
    lines = [f"Model: {assistant.brain.name}. Search: {assistant.retriever.mode}. Chunks: {count}.", "",
             "| Search | Questions | Hit@1 | Hit@4 | MRR |", "|---|---|---|---|---|"]

    modes = ["keyword"]
    if assistant.retriever.embedder:
        modes += ["vector", "hybrid"]
    if assistant.retriever.reranker:
        modes.append("best")
    for mode in modes:
        label = "hybrid + reranker" if mode == "best" else mode
        for kind in ("direct", "paraphrased"):
            group = [q for q in answerable if q["type"] == kind]
            ranks = [rank_of(q["evidence"], assistant.retriever.search(q["question"], 4, mode)) for q in group]
            lines.append(f"| {label} | {kind} ({len(group)}) | {sum(r == 1 for r in ranks) / len(group):.0%} "
                         f"| {sum(r is not None for r in ranks) / len(group):.0%} "
                         f"| {sum(1 / r for r in ranks if r) / len(group):.2f} |")

    answered = refused = fallbacks = 0
    times = []
    for q in questions:
        result = assistant.ask(q["question"])
        times.append(result.seconds)
        fallbacks += result.mode != assistant.brain.name
        if q["source"]:
            ok = result.answer != NO_ANSWER and q["source"] in {c.source for _, c in result.sources}
            answered += ok
        else:
            ok = result.answer == NO_ANSWER
            refused += ok
        if not ok:
            print(f"MISS: {q['question']}\n      -> {result.answer[:110]!r}")
        if assistant.brain.name.startswith("groq"):
            time.sleep(6)  # stay under the free-tier rate limit

    lines += ["", f"- Answered using the right file: {answered}/{len(answerable)}",
              f"- Correctly refused: {refused}/{len(unanswerable)}",
              f"- Median time per question: {statistics.median(times):.2f}s"]
    if fallbacks:
        lines.append(f"- WARNING: {fallbacks} questions fell back to offline mode, so rerun before quoting these")
    report = "\n".join(lines)
    print("\n" + report)
    (ROOT / "eval/results.md").write_text("# Evaluation results\n\n" + report + "\n")


if __name__ == "__main__":
    main()
