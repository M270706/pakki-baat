"""The tools the agent can choose from. None of them can change the store."""
from dataclasses import dataclass, field

from .retriever import Chunk
from .store import STATUSES

MAX_ROWS = 15


def _tool(name: str, description: str, properties: dict | None = None, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []}}}


_DAYS = {"type": "integer", "description": "How many days back, including today. Default 30."}
TOOLS = [
    _tool("check_inventory", "Current stock, price, reorder level and 30-day sales of products.", {
        "search": {"type": "string", "description": "Product name, category or SKU. Leave out for all products."},
        "only_low": {"type": "boolean", "description": "Only products at or below their reorder level."}}),
    _tool("find_order", "Everything about one order: status, items, total, payment, dates and days late.",
          {"order_id": {"type": "integer"}}, ["order_id"]),
    _tool("list_orders", "List orders, newest first, with the total count.", {
        "status": {"type": "string", "enum": list(STATUSES)},
        "late_only": {"type": "boolean", "description": "Only undelivered orders past their promised date."},
        "customer": {"type": "string", "description": "Customer name or part of it."}}),
    _tool("sales_summary", "Orders, units and revenue for a period, compared with the period before it.", {"days": _DAYS}),
    _tool("top_products", "Best or worst selling products in a period.", {
        "days": _DAYS, "limit": {"type": "integer", "description": "Default 5."},
        "worst": {"type": "boolean", "description": "True for the slowest sellers."}}),
    _tool("search_help_docs", "Search the store's policies and how-to guides: returns, refunds, shipping, COD, "
          "payments, discounts, adding products and troubleshooting.", {"query": {"type": "string"}}, ["query"]),
    _tool("propose_stock_change", "Prepare a stock update for the merchant to confirm. It does NOT change anything.", {
        "product": {"type": "string", "description": "SKU or product name"},
        "new_stock": {"type": "integer", "description": "The new total, not the difference"}}, ["product", "new_stock"]),
]


@dataclass
class ToolResult:
    name: str
    args: dict
    data: dict                                        # what the model sees
    chunks: list[tuple[int, Chunk]] = field(default_factory=list)  # help passages with citation numbers
    proposal: dict | None = None                      # a change waiting for the merchant's click


class Toolbox:
    def __init__(self, store, retriever, top_k: int):
        self.store, self.retriever, self.top_k = store, retriever, top_k

    def run(self, name: str, args: dict, first_citation: int = 1) -> ToolResult:
        """Run one tool. Mistakes come back as data, so the model can correct itself."""
        method = getattr(self, f"_{name}", None) if name in {t["function"]["name"] for t in TOOLS} else None
        if method is None:
            return ToolResult(name, args, {"error": f"There is no tool called {name}"})
        try:
            if name == "search_help_docs":
                return self._search_help_docs(args, first_citation)
            outcome = method(**args)
        except (TypeError, ValueError) as exc:
            return ToolResult(name, args, {"error": f"Invalid arguments: {exc}"})
        return outcome if isinstance(outcome, ToolResult) else ToolResult(name, args, outcome)

    def _check_inventory(self, search: str = "", only_low: bool = False) -> dict:
        rows = self.store.products(str(search or ""), bool(only_low))
        return {"count": len(rows), "products": rows[:MAX_ROWS]}

    def _find_order(self, order_id: int) -> dict:
        return self.store.order(int(order_id)) or {"error": f"Order {int(order_id)} does not exist"}

    def _list_orders(self, status: str = "", late_only: bool = False, customer: str = "") -> dict:
        if status and status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        rows = self.store.orders(status or "", bool(late_only), str(customer or ""))
        return {"count": len(rows), "shown": min(len(rows), MAX_ROWS), "orders": rows[:MAX_ROWS]}

    def _sales_summary(self, days: int = 30) -> dict:
        return self.store.sales(max(1, min(int(days), 365)))

    def _top_products(self, days: int = 30, limit: int = 5, worst: bool = False) -> dict:
        days = max(1, min(int(days), 365))
        return {"days": days, "products": self.store.top_products(days, max(1, min(int(limit), MAX_ROWS)), bool(worst))}

    def _search_help_docs(self, args: dict, first: int) -> ToolResult:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("query is required")
        chunks = list(enumerate(self.retriever.search(query, self.top_k), start=first))
        return ToolResult("search_help_docs", args, {
            "passages": [{"citation": f"[{n}]", "file": c.citation, "text": c.text} for n, c in chunks]}, chunks)

    def _propose_stock_change(self, product: str, new_stock: int) -> ToolResult:
        args, new_stock = {"product": product, "new_stock": new_stock}, int(new_stock)
        if not 0 <= new_stock <= 100_000:
            raise ValueError("new_stock must be between 0 and 100000")
        rows = self.store.products(str(product))
        exact = [r for r in rows if str(product).lower() in (r["sku"].lower(), r["name"].lower())]
        rows = exact or rows
        if len(rows) != 1:
            names = [f"{r['name']} ({r['sku']})" for r in rows[:MAX_ROWS]]
            return ToolResult("propose_stock_change", args, {
                "error": "Ask the merchant which product they mean" if rows else "No product matches", "matches": names})
        proposal = {"sku": rows[0]["sku"], "name": rows[0]["name"], "old": rows[0]["stock"], "new": new_stock}
        return ToolResult("propose_stock_change", args, {
            "status": "waiting for the merchant to click Confirm", **proposal}, proposal=proposal)
