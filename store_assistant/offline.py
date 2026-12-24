"""Backup for when there is no key or no internet: rules pick the tools and templates write the answer."""
import re
from types import SimpleNamespace

from .retriever import tokenize

NOT_FOUND = "I couldn't find that in your store data or help documents."
HELP = """Ask me the way you'd ask someone who works in your shop. For example:

- **Stock:** "Which products are running low?"
- **Orders:** "Where is order 1042?", "Show late orders"
- **Sales:** "How much did I sell this week?", "What are my best sellers?"
- **Policies and how-tos:** "How do I turn on COD?"
- **A bit of both:** "Order 1042 is late. Can the customer get a refund?"
- **Changing stock:** "Set stock of TS-BLK-M to 40" (nothing changes until you confirm)"""
_SMALL_TALK = [
    (r"(hi+|hello|hey+|namaste|good (morning|afternoon|evening))( there)?", 'Hi! What would you like to know about your shop? Type "help" if you want some ideas.'),
    (r"(ok(ay)? )?(thanks?|thank you|thx)( (a lot|so much|very much))?", "You're welcome!"),
    (r"(ok(ay)?|cool|great|nice|got it|bye|goodbye)", "Okay! Ask me if anything else comes up."),
    (r"(help|help me|what can you do|what can i ask( you)?|who are you|how are you)", HELP),
]
_FILLER = set(tokenize(
    "stock inventory price cost product item many much left available remaining show list check get give "
    "currently now store shop sell units quantity need reorder restock all"))
_DOC_FILLER = set(tokenize("order customer please want need work store shop get do can explain guide help setting policy"))


def small_talk(question: str) -> str | None:
    text = re.sub(r"[^a-z ]", "", question.lower()).strip()
    return next((reply for pattern, reply in _SMALL_TALK if re.fullmatch(pattern, text)), None)


def _days(text: str) -> int:
    number = re.search(r"(\d+)\s*days?", text)
    if number:
        return int(number.group(1))
    return next((n for word, n in (("today", 1), ("week", 7), ("year", 365)) if word in text), 30)


def _money(amount: int) -> str:
    return f"₹{amount:,}"


def _table(headings: list[str], rows: list[list]) -> str:
    lines = [headings, ["---"] * len(headings), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


class OfflineBrain:
    name = "offline"

    def decide(self, question, history, results, allow_tools, correction=""):
        if results:
            return SimpleNamespace(calls=[], answer=self._write(question, results))
        calls = [SimpleNamespace(id="", name=n, args=a) for n, a in self._choose(question, history)]
        return SimpleNamespace(calls=calls, answer="")

    def is_supported(self, question, answer, results):
        return True  # templates only copy values from the tool results

    def _choose(self, question: str, history: list) -> list[tuple[str, dict]]:
        q = question.lower()
        # Used only for help searches: the guides say "turn on".
        question = re.sub(r"\b(set ?up|enable|activate|switch on)\b", "turn on", question, flags=re.I)

        def has(pattern: str) -> bool:
            return bool(re.search(pattern, q))

        policy = has(r"refund|return|cancel|policy|compensat|allowed")
        order = re.search(r"(?:order|#)\s*(?:no\.?|number|id)?\s*#?\s*(\d{3,6})\b", q)
        order_id = int(order.group(1)) if order else None
        if order_id is None and has(r"\b(it|that order|this order|they|the customer)\b") and history:
            used = [r.args.get("order_id") for r in history[-1].results if r.name == "find_order"]
            order_id = used[-1] if used else None
        if order_id is not None:
            return [("find_order", {"order_id": order_id})] + (
                [("search_help_docs", {"query": question})] if policy else [])

        change = re.search(r"\b(?:set|update|change)\b(.*?)\bto\s+(\d+)\b", q)
        if change and "stock" in q and not has(r"\bhow (do|can|to)\b"):
            product = re.sub(r"\b(the|stock|of|for|quantity|level)\b", " ", change.group(1))
            return [("propose_stock_change", {"product": " ".join(product.split()), "new_stock": int(change.group(2))})]
        if has(r"\bhow (do|to|can|should|long)\b|\bset ?up\b|not (working|showing)|\berror\b|\bwhy\b|\bpolicy\b"):
            return [("search_help_docs", {"query": question})]
        if has(r"(best|top|worst|slow|least|most).{0,15}(sell|sold|product|item|popular)"):
            return [("top_products", {"days": _days(q), "worst": has(r"worst|slow|least")})]
        if has(r"\b(low|reorder|restock(ing)?|running out|out of stock|refill)\b"):
            return [("check_inventory", {"only_low": True})]
        if has(r"\b(sales?|revenue|earn(ed|ings?)?|turnover|income)\b|did (i|we) (sell|make)"):
            return [("sales_summary", {"days": _days(q)})]
        if has(r"\borders?\b") and not policy:
            if has(r"\b(late|delayed|overdue)\b"):
                return [("list_orders", {"late_only": True})]
            words = {"pending": "processing", "unshipped": "processing"}
            status = re.search(r"\b(processing|shipped|delivered|cancelled|returned|pending|unshipped)\b", q)
            return [("list_orders", {"status": words.get(status.group(1), status.group(1))} if status else {})]
        if has(r"\b(stock|inventory|price|costs?|how many|how much|available|left)\b"):
            terms = [w for w in re.findall(r"[a-z0-9-]+", q) if tokenize(w) and tokenize(w)[0] not in _FILLER]
            return [("check_inventory", {"search": " ".join(terms)})]
        return [("search_help_docs", {"query": question})]

    def _write(self, question: str, results: list) -> str:
        parts = [getattr(self, f"_write_{r.name}")(r, question) if "error" not in r.data
                 else r.data["error"] + "." + "".join(f"\n- {m}" for m in r.data.get("matches", []))
                 for r in results]
        return "\n\n".join(p for p in parts if p) or NOT_FOUND

    def _write_check_inventory(self, result, question):
        rows = [[p["name"], p["sku"], p["stock"], p["reorder_level"], p["units_sold_30_days"], _money(p["price_inr"])]
                for p in result.data["products"]]
        return rows and _table(["Product", "SKU", "Stock", "Reorder at", "Sold in 30 days", "Price"], rows)

    def _write_find_order(self, result, question):
        o = result.data
        late = f", **{o['days_late']} days late**" if o["days_late"] else ""
        items = ", ".join(f"{i['quantity']} × {i['name']}" for i in o["items"])
        end = f"Delivered on {o['delivered_on']}" if o["delivered_on"] else f"Promised by {o['promised_by']}{late}"
        return (f"**Order {o['order_id']}** for {o['customer']} ({o['city']}) is **{o['status']}**. {end}.\n\n"
                f"{items}. Total {_money(o['total_inr'])}, paid by {o['payment']}.")

    def _write_list_orders(self, result, question):
        rows = [[o["order_id"], o["customer"], o["status"], o["promised_by"], o["days_late"] or "-", _money(o["total_inr"])]
                for o in result.data["orders"]]
        return f"{result.data['count']} orders" + (f", showing {len(rows)}:\n\n" + _table(
            ["Order", "Customer", "Status", "Promised by", "Days late", "Total"], rows) if rows else " found.")

    def _write_sales_summary(self, result, question):
        now, change = result.data["current"], result.data["revenue_change_percent"]
        trend = "" if change is None else f" That is {abs(change)}% {'up' if change >= 0 else 'down'} on the period before."
        days = "Today" if result.data["days"] == 1 else f"In the last {result.data['days']} days"
        return (f"{days}: **{_money(now['revenue_inr'])}** from {now['orders']} orders ({now['units']} units, "
                f"average order {_money(now['average_order_inr'])}).{trend}")

    def _write_top_products(self, result, question):
        return _table(["Product", "Units", "Revenue"],
                      [[p["name"], p["units"], _money(p["revenue_inr"])] for p in result.data["products"]])

    def _write_propose_stock_change(self, result, question):
        d = result.data
        return f"Ready to change **{d['name']}** stock from {d['old']} to **{d['new']}**. Click Confirm to apply it."

    def _write_search_help_docs(self, result, question):
        """Quote the help section that covers most of the question's words."""
        question = result.args["query"]
        terms = {t for t in tokenize(question) if not t.isdigit()}
        terms = terms - _DOC_FILLER or terms
        best, best_score = None, 0.0
        for number, chunk in result.chunks:
            covered = len(terms & set(tokenize(f"{chunk.location} {chunk.text}"))) / max(len(terms), 1)
            score = covered + len(terms & set(tokenize(chunk.location))) / max(len(terms), 1)
            if covered >= 0.6 and score > best_score:
                best, best_score = (number, chunk), score
        if not best:
            return ""
        number, chunk = best
        body = chunk.text.split("\n", 1)[-1].strip()
        return (f"**{chunk.location}**\n\n" if chunk.location else "") + f"{body} [{number}]"
