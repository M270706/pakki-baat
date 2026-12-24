"""Tests run offline: no API key and no model download needed."""
import json
import sqlite3
from datetime import date, timedelta

import pytest

from store_assistant import Assistant
from store_assistant import llm
from store_assistant.config import Settings
from store_assistant.llm import Call, ChatAPI, Decision, LLMBrain, load_brain
from store_assistant.loaders import load_bytes
from store_assistant.offline import NOT_FOUND, OfflineBrain, small_talk
from store_assistant.retriever import Chunk, HybridRetriever
from store_assistant.store import Store
from store_assistant.tools import TOOLS


@pytest.fixture
def settings(tmp_path):
    return Settings(database=tmp_path / "store.db")


@pytest.fixture
def store(settings):
    return Store(settings.database)


@pytest.fixture
def make(settings):
    return lambda brain=None: Assistant(settings, embedder=None, brain=brain or OfflineBrain())


class ScriptedBrain(OfflineBrain):
    """Plays back prepared decisions so every path through the agent can be tested."""
    name = "scripted"

    def __init__(self, decisions, verdicts=(True,)):
        self.decisions, self.verdicts, self.seen = list(decisions), list(verdicts), []

    def decide(self, question, history, results, allow_tools, correction=""):
        self.seen.append((len(results), allow_tools, bool(correction)))
        return self.decisions.pop(0)

    def is_supported(self, question, answer, results):
        return self.verdicts.pop(0)


def use(name, **args):
    return Decision([Call("1", name, args)])


# --- store data ---

def test_example_order_is_late(store):
    order = store.order(1042)
    assert order["status"] == "shipped" and order["payment"] == "COD" and order["days_late"] == 5 and order["items"]


def test_low_stock_matches_the_reorder_level(store):
    low = store.products(only_low=True)
    assert low and all(p["stock"] <= p["reorder_level"] for p in low)


def test_product_search_handles_plurals_and_hyphens(store):
    assert [p["sku"] for p in store.products("black t-shirts")] == ["TS-BLK-M"]
    assert store.products("spaceship") == []


def test_sales_ignore_cancelled_orders(store):
    before = store.sales(30)["current"]
    order = next(o for o in store.orders("delivered") if o["ordered_on"] > (date.today() - timedelta(29)).isoformat())
    store._write("UPDATE orders SET status = 'cancelled' WHERE id = ?", (order["order_id"],))
    after = store.sales(30)["current"]
    assert before["revenue_inr"] - after["revenue_inr"] == order["total_inr"]


def test_agent_queries_cannot_write(store):
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        store._read("DELETE FROM orders")


def test_search_text_is_never_run_as_sql(store):
    assert store.orders(customer="' OR 1=1 --") == [] and len(store.orders()) == 90


def test_live_data_changes_the_answer(make):
    assistant = make()
    order_id = assistant.store.place_demo_order()
    assert "processing" in assistant.ask(f"Where is order {order_id}?").answer


# --- tools ---

def test_every_tool_has_an_implementation(make):
    toolbox = make().toolbox
    assert all(hasattr(toolbox, f"_{t['function']['name']}") for t in TOOLS)


@pytest.mark.parametrize("name,args", [
    ("drop_tables", {}), ("find_order", {}), ("find_order", {"order_id": "abc"}), ("find_order", {"order_id": 1}),
    ("list_orders", {"status": "lost"}), ("check_inventory", {"colour": "red"}), ("search_help_docs", {}),
    ("propose_stock_change", {"product": "TS-BLK-M", "new_stock": -5}),
])
def test_bad_tool_calls_return_an_error(make, name, args):
    assert "error" in make().toolbox.run(name, args).data


def test_stock_change_needs_a_confirmation(make):
    assistant = make()
    result = assistant.ask("Set stock of TS-BLK-M to 40")
    assert result.proposal == {"sku": "TS-BLK-M", "name": "Black Cotton T-Shirt (M)", "old": 6, "new": 40}
    assert assistant.store.products("TS-BLK-M")[0]["stock"] == 6
    assert assistant.store.set_stock("TS-BLK-M", 6, 40)
    assert assistant.store.products("TS-BLK-M")[0]["stock"] == 40


def test_outdated_confirmation_is_rejected(store):
    assert store.set_stock("TS-BLK-M", 5, 40) is False


def test_unclear_product_asks_which_one(make):
    result = make().ask("Set stock of kurta to 5")
    assert result.proposal is None and "KR-IND-M" in result.answer


# --- agent ---

def test_combines_an_order_with_a_policy(make):
    result = make().ask("Order 1042 is late. Can the customer get a refund?")
    assert result.tools == ["find_order", "search_help_docs"]
    assert "5 days late" in result.answer and "3 days past" in result.answer
    assert result.sources[0][1].citation == "returns_and_refunds.md, Late orders"


def test_follow_up_remembers_the_order(make):
    assistant = make()
    first = assistant.ask("Where is order 1042?")
    assert assistant.ask("Can they cancel it?", [first]).results[0].args == {"order_id": 1042}


def test_citation_numbers_continue_across_searches(make):
    brain = ScriptedBrain([use("search_help_docs", query="COD fee"), use("search_help_docs", query="refund time"),
                           Decision(answer="Done [5].")])
    result = make(brain).ask("fees and refunds?")
    numbers = [n for r in result.results for n, _ in r.chunks]
    assert numbers == list(range(1, len(numbers) + 1)) and [n for n, _ in result.sources] == [5]


def test_unsupported_answer_is_corrected_once(make):
    brain = ScriptedBrain([use("find_order", order_id=1042), Decision(answer="It is early."),
                           Decision(answer="It is late.")], verdicts=[False, True])
    assert make(brain).ask("order 1042?").answer == "It is late."
    assert brain.seen[-1] == (1, False, True)


def test_gives_up_when_answers_stay_unsupported(make):
    brain = ScriptedBrain([use("find_order", order_id=1042), Decision(answer="a"), Decision(answer="b")], [False, False])
    result = make(brain).ask("order 1042?")
    assert result.answer == NOT_FOUND


def test_figures_without_a_tool_are_rejected(make):
    brain = ScriptedBrain([Decision(answer="You sold ₹5000."), use("sales_summary", days=7), Decision(answer="Real answer.")])
    result = make(brain).ask("sales?")
    assert result.answer == "Real answer." and result.tools == ["sales_summary"]


def test_tool_use_is_capped(make):
    rounds = Settings().max_tool_rounds
    brain = ScriptedBrain([use("sales_summary", days=n + 1) for n in range(rounds)] + [Decision(answer="ok")])
    make(brain).ask("sales?")
    assert brain.seen[-1][1] is False


def test_rejected_answer_hides_its_proposal(make):
    brain = ScriptedBrain([use("propose_stock_change", product="TS-BLK-M", new_stock=1), Decision(answer="a"),
                           Decision(answer="b")], [False, False])
    assert make(brain).ask("change stock").proposal is None


# --- everyday questions, offline ---

@pytest.mark.parametrize("question,tool", [
    ("Which products are running low?", "check_inventory"), ("how many black t-shirts are left", "check_inventory"),
    ("price of jute bag", "check_inventory"), ("show late orders", "list_orders"), ("pending orders", "list_orders"),
    ("How much did I sell this week?", "sales_summary"), ("best sellers this month", "top_products"),
    ("slowest selling products", "top_products"), ("How do I update stock?", "search_help_docs"),
    ("what is your return policy", "search_help_docs"), ("my discount code is not working", "search_help_docs"),
])
def test_offline_picks_the_right_tool(make, question, tool):
    result = make().ask(question)
    assert result.tools == [tool] and result.answer != NOT_FOUND


@pytest.mark.parametrize("question", ["who is the prime minister of india", "how do i cook paneer", "weather today", "asdf"])
def test_off_topic_questions_are_refused(make, question):
    assert make().ask(question).answer == NOT_FOUND


def test_offline_help_answers_quote_the_right_section(make):
    assert "Add cash on delivery" in make().ask("How do I set up COD?").answer


def test_small_talk():
    assert small_talk("Hello!") and small_talk("what can you do?") and small_talk("high stock") is None


# --- language model ---

def test_llm_messages_and_tool_calls(make):
    sent = []

    def chat(messages, tools=None, max_tokens=0):
        sent.append((messages, tools))
        if tools and len(sent) == 1:
            return {"content": None, "tool_calls": [{"id": "x", "function": {
                "name": "find_order", "arguments": '{"order_id": 1042, "extra": null}'}}]}
        return {"content": "SUPPORTED" if "one word" in messages[0]["content"] else "It is 5 days late."}

    result = make(LLMBrain(chat, "fake")).ask("Where is order 1042?")
    assert result.answer == "It is 5 days late." and result.mode == "fake"
    tool_message = sent[1][0][-1]
    assert tool_message["role"] == "tool" and json.loads(tool_message["content"])["days_late"] == 5


def test_failed_llm_falls_back_to_offline(make):
    def broken(messages, tools=None):
        raise ConnectionError("no internet")

    result = make(LLMBrain(broken, "groq")).ask("Where is order 1042?")
    assert result.mode == "offline" and "5 days late" in result.answer and "offline mode" in result.trace[0]


def test_rate_limit_is_retried(monkeypatch):
    class Reply:
        def __init__(self, code):
            self.status_code, self.text, self.headers = code, "", {"retry-after": "1.5"}

        def raise_for_status(self):
            assert self.status_code == 200

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    replies, waits = [Reply(429), Reply(200)], []
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(llm.time, "sleep", lambda s: s and waits.append(s))
    assert ChatAPI("http://x", "m")([])["content"] == "ok" and waits == [2.0]


def test_long_rate_limit_stops_at_once(monkeypatch, make):
    class Reply:
        status_code, text, headers = 429, "", {"retry-after": "600"}

    calls = []
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: calls.append(1) or Reply())
    result = make(LLMBrain(ChatAPI("http://x", "m"), "groq")).ask("Where is order 1042?")
    assert len(calls) == 1 and result.mode == "offline" and "free limit" in result.trace[0]


def test_a_second_model_checks_the_answer(make):
    used = []

    def answer(messages, tools=None, max_tokens=0):
        used.append("main")
        return {"content": "Done.", "tool_calls": [{"function": {"name": "sales_summary", "arguments": "{}"}}] if len(used) == 1 else None}

    def checker(messages, tools=None, max_tokens=0):
        used.append("checker")
        return {"content": "SUPPORTED"}

    assert make(LLMBrain(answer, "fake", checker)).ask("sales?").answer == "Done."
    assert used == ["main", "main", "checker"]


def test_missing_groq_key_is_reported():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        load_brain(Settings(llm_provider="groq", groq_api_key=""))


# --- help documents ---

def test_markdown_is_split_by_section():
    pages = load_bytes(b"# Guide\n## One\ntext a\n## Two\ntext b", "g.md")
    assert [(p.location, p.text) for p in pages] == [("One", "Guide > One\ntext a"), ("Two", "Guide > Two\ntext b")]


@pytest.mark.parametrize("name,data", [("a.exe", b"x"), ("a.txt", b"  "), ("a.pdf", b"not a pdf")])
def test_bad_files_give_a_clear_error(name, data):
    with pytest.raises(ValueError, match=name):
        load_bytes(data, name)


def test_uploaded_help_file_is_searchable(make):
    assistant = make()
    assert assistant.add_help_file(b"Gift wrapping costs 50 rupees per box.", "gifts.txt") == 1
    assert "50 rupees" in assistant.ask("gift wrapping").answer
    assert assistant.add_help_file(b"Gift wrapping costs 50 rupees per box.", "gifts.txt") == 0


def test_reranker_changes_the_order():
    retriever = HybridRetriever(reranker=lambda query, texts: [float("best" in t) for t in texts])
    retriever.add([Chunk("1", "noise noise", "a", ""), Chunk("2", "noise best", "b", "")])
    assert retriever.search("noise", k=1)[0].id == "2"
