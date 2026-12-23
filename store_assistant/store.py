"""The demo store: an SQLite database plus every query the assistant can run.

The agent only ever gets the read methods, on a connection SQLite opens as read-only.
The write methods are called by the app, after a person clicks a button.
"""
import random
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE products (sku TEXT PRIMARY KEY, name TEXT, category TEXT, price INTEGER,
                       stock INTEGER CHECK (stock >= 0), reorder_level INTEGER);
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), ordered_on TEXT,
                     status TEXT, payment TEXT, promised_by TEXT, delivered_on TEXT);
CREATE TABLE order_items (order_id INTEGER REFERENCES orders(id), sku TEXT REFERENCES products(sku),
                          quantity INTEGER, unit_price INTEGER);
"""
STATUSES = ("processing", "shipped", "delivered", "cancelled", "returned")
PRODUCTS = [  # sku, name, category, price in rupees, stock, reorder level
    ("TS-BLK-M", "Black Cotton T-Shirt (M)", "T-Shirts", 499, 6, 15),
    ("TS-WHT-M", "White Cotton T-Shirt (M)", "T-Shirts", 499, 48, 15),
    ("TS-BLU-L", "Blue Striped T-Shirt (L)", "T-Shirts", 599, 27, 12),
    ("KR-IND-M", "Indigo Block Print Kurta (M)", "Kurtas", 1299, 9, 10),
    ("KR-WHT-L", "White Chikankari Kurta (L)", "Kurtas", 1799, 22, 8),
    ("KR-MRN-S", "Maroon Festive Kurta (S)", "Kurtas", 1599, 0, 6),
    ("JN-BLU-32", "Blue Slim Jeans (32)", "Jeans", 1499, 31, 10),
    ("JN-BLK-34", "Black Straight Jeans (34)", "Jeans", 1599, 14, 10),
    ("SR-RED-F", "Red Cotton Saree", "Sarees", 2199, 11, 5),
    ("SR-GRN-F", "Green Silk Blend Saree", "Sarees", 3499, 4, 5),
    ("DP-YLW-F", "Yellow Dupatta", "Accessories", 399, 60, 20),
    ("BG-JUT-F", "Jute Tote Bag", "Accessories", 349, 85, 20),
]
CUSTOMERS = [("Aarav Mehta", "Mumbai"), ("Diya Nair", "Kochi"), ("Kabir Singh", "Delhi"), ("Ananya Rao", "Bengaluru"),
             ("Rohan Das", "Kolkata"), ("Isha Patel", "Ahmedabad"), ("Vivaan Joshi", "Pune"), ("Meera Iyer", "Chennai")]


def create_demo_store(path: Path, today: date | None = None) -> None:
    """Write a fresh database of made-up data, dated relative to today. Always the same orders."""
    today, rng = today or date.today(), random.Random(7)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO products VALUES (?,?,?,?,?,?)", PRODUCTS)
        db.executemany("INSERT INTO customers (name, city) VALUES (?,?)", CUSTOMERS)
        weights = [9, 7, 4, 6, 4, 3, 6, 3, 3, 2, 5, 6]
        for number, age in enumerate(sorted((rng.randint(0, 75) for _ in range(90)), reverse=True)):
            order_id, ordered = 1001 + number, today - timedelta(days=age)
            promised, delivered = ordered + timedelta(days=6), None
            if age > 7:
                status = rng.choices(["delivered", "cancelled", "returned"], [88, 7, 5])[0]
            else:
                status = rng.choice(["processing", "shipped"]) if age > 1 else "processing"
            if order_id == 1042:  # fixed example: a late cash on delivery order
                status, promised = "shipped", today - timedelta(days=5)
                ordered = promised - timedelta(days=6)
            if order_id in (1055, 1063):
                status, promised = "shipped", today - timedelta(days=2)
                ordered = promised - timedelta(days=6)
            if status in ("delivered", "returned"):
                delivered = min(ordered + timedelta(days=rng.randint(3, 7)), today)
            payment = "COD" if order_id == 1042 else rng.choice(["COD", "UPI", "Card"])
            db.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?)",
                       (order_id, rng.randint(1, len(CUSTOMERS)), ordered.isoformat(), status, payment,
                        promised.isoformat(), delivered and delivered.isoformat()))
            for product in {p[0]: p for p in rng.choices(PRODUCTS, weights, k=rng.randint(1, 3))}.values():
                db.execute("INSERT INTO order_items VALUES (?,?,?,?)",
                           (order_id, product[0], rng.randint(1, 2), product[3]))


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            create_demo_store(self.path)

    def _read(self, sql: str, values=()) -> list[dict]:
        with closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(sql, values)]

    def _write(self, sql: str, values=()) -> int:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, values).rowcount

    # --- read methods (available to the agent) ---

    def products(self, search: str = "", only_low: bool = False) -> list[dict]:
        """Products with recent sales. Every word of the search must match."""
        rows = self._read("""
            SELECT p.sku, p.name, p.category, p.price AS price_inr, p.stock, p.reorder_level,
                   p.stock <= p.reorder_level AS is_low,
                   COALESCE((SELECT SUM(i.quantity) FROM order_items i JOIN orders o ON o.id = i.order_id
                             WHERE i.sku = p.sku AND o.status NOT IN ('cancelled', 'returned')
                               AND o.ordered_on > ?), 0) AS units_sold_30_days
            FROM products p ORDER BY p.stock""", (self._since(30),))
        found = []
        for row in rows:
            text = f"{row['sku']} {row['name']} {row['category']}".lower().replace("-", "")
            terms = [w.rstrip("s") for w in search.lower().replace("-", "").split()]
            if all(term in text for term in terms) and (row["is_low"] or not only_low):
                row["is_low"] = bool(row["is_low"])
                found.append(row)
        return found

    def order(self, order_id: int) -> dict | None:
        rows = self._orders("o.id = ?", (order_id,))
        if not rows:
            return None
        items = self._read("""SELECT p.name, i.quantity, i.unit_price AS unit_price_inr FROM order_items i
                              JOIN products p ON p.sku = i.sku WHERE i.order_id = ?""", (order_id,))
        return {**rows[0], "items": items}

    def orders(self, status: str = "", late_only: bool = False, customer: str = "") -> list[dict]:
        where, values = ["1 = 1"], []
        if status:
            where.append("o.status = ?")
            values.append(status)
        if customer:
            where.append("c.name LIKE ?")
            values.append(f"%{customer}%")
        rows = self._orders(" AND ".join(where), values)
        return [r for r in rows if r["days_late"] > 0] if late_only else rows

    def _orders(self, where: str, values) -> list[dict]:
        rows = self._read(f"""
            SELECT o.id AS order_id, c.name AS customer, c.city, o.ordered_on, o.status, o.payment, o.promised_by,
                   o.delivered_on, (SELECT SUM(quantity * unit_price) FROM order_items WHERE order_id = o.id) AS total_inr
            FROM orders o JOIN customers c ON c.id = o.customer_id WHERE {where} ORDER BY o.id DESC""", values)
        for row in rows:
            waiting = row["status"] in ("processing", "shipped")
            late = (date.today() - date.fromisoformat(row["promised_by"])).days
            row["days_late"] = max(late, 0) if waiting else 0
        return rows

    def sales(self, days: int) -> dict:
        """Totals for the last N days (today included) and the N days before that."""
        def period(start: str, end: str) -> dict:
            row = self._read("""
                SELECT COUNT(DISTINCT o.id) AS orders, COALESCE(SUM(i.quantity), 0) AS units,
                       COALESCE(SUM(i.quantity * i.unit_price), 0) AS revenue_inr
                FROM orders o JOIN order_items i ON i.order_id = o.id
                WHERE o.status NOT IN ('cancelled', 'returned') AND o.ordered_on > ? AND o.ordered_on <= ?""",
                             (start, end))[0]
            row["average_order_inr"] = round(row["revenue_inr"] / row["orders"]) if row["orders"] else 0
            return row

        now, before = period(self._since(days), self._since(0)), period(self._since(2 * days), self._since(days))
        change = (round(100 * (now["revenue_inr"] - before["revenue_inr"]) / before["revenue_inr"])
                  if before["revenue_inr"] else None)
        return {"days": days, "current": now, "previous_period": before, "revenue_change_percent": change,
                "note": "Cancelled and returned orders are not counted"}

    def top_products(self, days: int, limit: int, worst: bool = False) -> list[dict]:
        return self._read(f"""
            SELECT p.name, p.sku, COALESCE(SUM(s.quantity), 0) AS units,
                   COALESCE(SUM(s.quantity * s.unit_price), 0) AS revenue_inr
            FROM products p LEFT JOIN (
                SELECT i.* FROM order_items i JOIN orders o ON o.id = i.order_id
                WHERE o.status NOT IN ('cancelled', 'returned') AND o.ordered_on > ?) s ON s.sku = p.sku
            GROUP BY p.sku ORDER BY units {'ASC' if worst else 'DESC'}, revenue_inr {'ASC' if worst else 'DESC'}
            LIMIT ?""", (self._since(days), limit))

    @staticmethod
    def _since(days: int) -> str:
        return (date.today() - timedelta(days=days)).isoformat()

    # --- write methods (called only by the app after a click) ---

    def set_stock(self, sku: str, expected: int, new: int) -> bool:
        """Change stock only if it still has the value the person saw when confirming."""
        return self._write("UPDATE products SET stock = ? WHERE sku = ? AND stock = ?", (new, sku, expected)) == 1

    def place_demo_order(self) -> int:
        """Simulate one new customer order, so the live data changes."""
        product = random.choice([p for p in self.products() if p["stock"] > 0])
        today = date.today()
        with closing(sqlite3.connect(self.path)) as db, db:
            order_id = db.execute(
                "INSERT INTO orders (customer_id, ordered_on, status, payment, promised_by) VALUES (?,?,?,?,?)",
                (random.randint(1, len(CUSTOMERS)), today.isoformat(), "processing", "UPI",
                 (today + timedelta(days=6)).isoformat())).lastrowid
            db.execute("INSERT INTO order_items VALUES (?,?,1,?)", (order_id, product["sku"], product["price_inr"]))
            db.execute("UPDATE products SET stock = stock - 1 WHERE sku = ?", (product["sku"],))
        return order_id
