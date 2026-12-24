"""Measure the assistant: python eval/run_eval.py

Agent:  did it call the right tools, and does the answer contain the true value from the database?
Search: was the right help section first (Hit@1) or in the top three (Hit@3)?
Uses its own copy of the demo store, so your changes in the app don't affect it.
If the free limit runs out, run it again later and it continues. Add --fresh to start over.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROGRESS = ROOT / "eval/progress.json"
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


def load_progress(model: str) -> dict:
    """Answers from an unfinished run with the same model."""
    if "--fresh" not in sys.argv and PROGRESS.exists():
        saved = json.loads(PROGRESS.read_text())
        if saved["model"] == model:
            return saved["answers"]
    return {}


def ask_all(assistant, questions: list[dict]) -> dict | None:
    """Ask every question. Returns None if the free limit runs out; progress is kept for next time."""
    facts, name = expected_facts(assistant.store), assistant.brain.name
    done = load_progress(name)
    if done:
        print(f"Continuing: {len(done)} of {len(questions)} questions were already answered")
    for number, q in enumerate(questions, 1):
        if q["question"] in done:
            continue
        print(f"[{number}/{len(questions)}] {q['question']}", flush=True)
        result = assistant.ask(q["question"])
        if result.mode != name:
            print(f"\nStopped: {result.trace[0]}\n{len(done)} of {len(questions)} answers are saved. "
                  "Run the same command later and it will continue from here.")
            return None
        if q["tools"]:
            tools_ok = set(q["tools"]) <= set(result.tools)
            answer_ok = simple(facts.get(q["fact"], q["fact"])) in simple(result.answer)
        else:
            tools_ok, answer_ok = True, NOT_FOUND in result.answer
        done[q["question"]] = {"tools_ok": tools_ok, "answer_ok": answer_ok, "tools": result.tools, "answer": result.answer}
        PROGRESS.write_text(json.dumps({"model": name, "answers": done}, ensure_ascii=False, indent=1))
    return done


def main() -> None:
    data = json.loads((ROOT / "eval/questions.json").read_text())
    with tempfile.TemporaryDirectory() as folder:
        assistant = Assistant(Settings(database=Path(folder) / "store.db"))
        if assistant.brain.name.startswith("groq"):
            # The free plan allows about 10 requests and 8,000 tokens a minute for each model.
            for api in (assistant.brain.chat, assistant.brain.checker):
                api.min_gap, api.max_wait = 10, 90
            print("This takes about 10 minutes, because it stays within Groq's free limit.\n")
        done = ask_all(assistant, data["agent"])
        if done is None:
            sys.exit(1)
        on_topic = [done[q["question"]] for q in data["agent"] if q["tools"]]
        off_topic = [done[q["question"]] for q in data["agent"] if not q["tools"]]
        for q in data["agent"]:
            a = done[q["question"]]
            if not (a["tools_ok"] and a["answer_ok"]):
                print(f"\nMISS: {q['question']}\n      tools {a['tools']} -> {a['answer'][:200]!r}")

        lines = [f"Model: {assistant.brain.name}. Search: {assistant.retriever.mode}.", "",
                 "| Agent | Score |", "|---|---|",
                 f"| Called the right tools | {sum(a['tools_ok'] for a in on_topic)}/{len(on_topic)} |",
                 f"| Answer contains the true value | {sum(a['answer_ok'] for a in on_topic)}/{len(on_topic)} |",
                 f"| Refused off-topic questions | {sum(a['answer_ok'] for a in off_topic)}/{len(off_topic)} |", ""]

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
    PROGRESS.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
