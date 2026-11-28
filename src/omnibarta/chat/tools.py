"""The shop's facts and actions. Orders are SAMPLE data until a real order system is connected."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

import yaml

from omnibarta.catalog import Catalog, Product

SAMPLE_ORDERS = [
    # id, customer, product, status, total
    ("TT-1001", "demo", "EWEADN E7 (White)", "processing", 1320),
    ("TT-1002", "demo", "Fantech Sven MP80 Mouse Pad", "shipped", 620),
    ("TT-1003", "demo", "AULA F75 Keyboard", "delivered", 5169),
    ("TT-2001", "someone-else", "GameSir Nova 2 Lite", "processing", 3320),
]


@dataclass
class Order:
    order_id: str
    customer: str
    item: str
    status: str  # processing | shipped | delivered | cancelled
    total_bdt: float


class Shop:
    def __init__(self, catalog_path: str | Path, policy_path: str | Path, orders_path: str | Path = ":memory:") -> None:
        catalog = Catalog(catalog_path)
        self.products: list[Product] = catalog.all()
        catalog.close()
        self.by_id = {p.product_id: p for p in self.products}
        self.policies = yaml.safe_load(Path(policy_path).read_text(encoding="utf-8"))
        if str(orders_path) != ":memory:":
            Path(orders_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(orders_path, check_same_thread=False)
        # The web server calls this from several threads, which must not share a transaction.
        self._lock = threading.RLock()
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS orders (id TEXT PRIMARY KEY, customer TEXT, item TEXT, status TEXT, total REAL)")
            self.db.execute("CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY, customer TEXT, reason TEXT, summary TEXT)")
            self.db.executemany("INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?, ?)", SAMPLE_ORDERS)

    def search(self, category: str | None = None, max_price: float | None = None, limit: int = 5) -> list[Product]:
        """Products of a type within a budget: in-stock first, then closest to the budget."""
        found = [
            p for p in self.products
            if (category is None or category in p.categories) and (max_price is None or p.price_bdt <= max_price)
        ]
        found.sort(key=lambda p: (not p.in_stock, -p.price_bdt if max_price else p.price_bdt, p.product_id))
        return found[:limit]

    def order(self, customer: str, order_id: str) -> Order | None:
        """Only the customer's own orders are ever returned."""
        with self._lock:
            row = self.db.execute("SELECT * FROM orders WHERE id = ? AND customer = ?", (order_id, customer)).fetchone()
        return Order(*row) if row else None

    def order_ids(self, customer: str) -> list[str]:
        with self._lock:
            rows = self.db.execute("SELECT id FROM orders WHERE customer = ? ORDER BY id", (customer,)).fetchall()
        return [row[0] for row in rows]

    def add_sample_orders(self, customer: str) -> list[str]:
        """Give a new account two SAMPLE orders of its own, so order questions can be tried."""
        with self._lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")  # two sign-ups must not pick the same number
            highest = self.db.execute(
                "SELECT MAX(CAST(SUBSTR(id, 4) AS INTEGER)) FROM orders WHERE CAST(SUBSTR(id, 4) AS INTEGER) >= 3000"
            ).fetchone()[0]
            number = (highest or 3000) + 1
            for offset, (_, _, item, status, total) in enumerate(SAMPLE_ORDERS[:2]):
                self.db.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
                                (f"TT-{number + offset}", customer, item, status, total))  # fmt: skip
        return self.order_ids(customer)

    def cancel(self, customer: str, order_id: str) -> bool:
        """Cancel an order that has not shipped. Returns whether anything changed."""
        with self._lock, self.db:
            changed = self.db.execute(
                "UPDATE orders SET status = 'cancelled' WHERE id = ? AND customer = ? AND status = 'processing'",
                (order_id, customer),
            ).rowcount
        return changed == 1

    def ticket(self, customer: str, reason: str, summary: str) -> str:
        with self._lock, self.db:
            number = self.db.execute("INSERT INTO tickets (customer, reason, summary) VALUES (?, ?, ?)",
                                     (customer, reason, summary[:2000])).lastrowid  # fmt: skip
        return f"HELP-{number:04d}"
