"""Measure the assistant: python eval/run_eval.py

Agent:  did it call the right tools, and does the answer contain the true value from the database?
Search: was the right help section first (Hit@1) or in the top three (Hit@3)?
Uses its own copy of the demo store, so your changes in the app don't affect it.
"""
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from store_assistant import Assistant  # noqa: E402
from store_assistant.config import Settings  # noqa: E402
from store_assistant.offline import NOT_FOUND  # noqa: E402


def expected_facts(store) -> dict[str, str]:
    """True values, read straight from the database when the evaluation runs."""
    return {
        "low_product": store.products(only_low=True)[1]["name"],
        "jute_stock": str(store.products("jute")[0]["stock"]),
        "saree_price": str(store.products("red saree")[0]["price_inr"]),
        "kurta_out": next(p["name"] for p in store.products("kurta") if p["stock"] == 0),
        "1042_status": "late", "1042_item": store.order(1042)["items"][0]["name"],
        "1055_customer": store.order(1055)["customer"],
        "late_count": str(len(store.orders(late_only=True))),
        "processing_count": str(len(store.orders("processing"))),
        "week_revenue": str(store.sales(7)["current"]["revenue_inr"]),
        "month_revenue": str(store.sales(30)["current"]["revenue_inr"]),
        "best_seller": store.top_products(30, 1)[0]["name"],
        "slowest": store.top_products(30, 1, worst=True)[0]["name"],
    }


def simple(text: str) -> str:
    return " ".join(text.replace(",", "").replace("*", "").replace("\u202f", " ").replace("\u2011", "-").lower().split())


def main() -> None:
    data = json.loads((ROOT / "eval/questions.json").read_text())
    with tempfile.TemporaryDirectory() as folder:
        assistant = Assistant(Settings(database=Path(folder) / "store.db"))
        online = assistant.brain.name.startswith("groq")
        facts = expected_facts(assistant.store)
        lines = [f"Model: {assistant.brain.name}. Search: {assistant.retriever.mode}.", ""]

        right_tools = right_facts = refused = fallbacks = 0
        times = []
        on_topic = [q for q in data["agent"] if q["tools"]]
        for q in data["agent"]:
            result = assistant.ask(q["question"])
            times.append(result.seconds)
            fallbacks += result.mode != assistant.brain.name
            if q["tools"]:
                tools_ok = set(q["tools"]) <= set(result.tools)
                fact_ok = simple(facts.get(q["fact"], q["fact"])) in simple(result.answer)
                right_tools, right_facts, ok = right_tools + tools_ok, right_facts + fact_ok, tools_ok and fact_ok
            else:
                ok = NOT_FOUND in result.answer
                refused += ok
            if not ok:
                print(f"MISS: {q['question']}\n      tools {result.tools} -> {result.answer[:110]!r}")
            if online:
                time.sleep(8)  # stay under the free-tier rate limit
        lines += ["| Agent | Score |", "|---|---|",
                  f"| Called the right tools | {right_tools}/{len(on_topic)} |",
                  f"| Answer contains the true value | {right_facts}/{len(on_topic)} |",
                  f"| Refused off-topic questions | {refused}/{len(data['agent']) - len(on_topic)} |",
                  f"| Median time per question | {statistics.median(times):.2f}s |", ""]
        if fallbacks:
            lines += [f"WARNING: {fallbacks} questions fell back to offline mode. Rerun before quoting these.", ""]

        retriever = assistant.retriever
        modes = ["keyword"] + (["vector", "hybrid"] if retriever.embedder else []) + (["best"] if retriever.reranker else [])
        lines += [f"| Help search ({len(data['search'])} questions) | Hit@1 | Hit@3 |", "|---|---|---|"]
        for mode in modes:
            found = [[c.location for c in retriever.search(q["question"], 3, mode)] for q in data["search"]]
            first = sum(f[:1] == [q["section"]] for f, q in zip(found, data["search"]))
            top = sum(q["section"] in f for f, q in zip(found, data["search"]))
            total = len(data["search"])
            lines.append(f"| {'hybrid + reranker' if mode == 'best' else mode} | {first / total:.0%} | {top / total:.0%} |")

    report = "\n".join(lines)
    print("\n" + report)
    (ROOT / "eval/results.md").write_text("# Evaluation results\n\n" + report + "\n")


if __name__ == "__main__":
    main()
