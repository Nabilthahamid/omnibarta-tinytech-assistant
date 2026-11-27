"""Which product, type, budget and order a message names.

The trained model's detail tags come first. Each tagged piece of text must make sense (a real
product, a known type, an amount, a number); otherwise the programmed rules read the whole
message, as a backup.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from omnibarta.catalog import Product
from omnibarta.chat import matcher


@dataclass
class Details:
    product: Product | None
    choices: list[Product]
    category: str | None
    budget: float | None
    order: str | None
    from_model: tuple[str, ...] = ()  # which of these the model supplied


def _order(value: str) -> str | None:
    found = re.search(r"(?<!\d)(\d{3,8})(?!\d)", matcher.normalise(value))
    return f"TT-{found.group(1)}" if found else None


def _amount(value: str) -> float | None:
    found = re.search(r"(\d+(?:\.\d+)?)\s*(k)?", matcher.normalise(value).replace(",", ""))
    if not found:
        return None
    amount = float(found.group(1)) * (1000 if found.group(2) else 1)
    return amount if amount >= 100 else None  # "5" in "5 hazar" is not an amount by itself


def extract(text: str, slots: list[tuple[str, str]], names: matcher.ProductMatcher,
            categories: dict[str, list[str]], use_model: bool = True, use_rules: bool = True) -> Details:  # fmt: skip
    """``slots`` are the model's ``(kind, text)`` pairs. The two switches exist to compare methods."""
    tagged: dict[str, list[str]] = {}
    for kind, value in slots if use_model else []:
        tagged.setdefault(kind, []).append(value)
    used: list[str] = []

    whole = matcher.normalise(text)

    def cut_number(value: str) -> bool:
        """The tag holds only part of a number, such as '500' out of '1,500'."""
        piece = matcher.normalise(value).strip()
        return bool(piece) and piece in whole and not re.search(
            rf"(?<!\d)(?<!\d[,.]){re.escape(piece)}(?![,.]?\d)", whole)

    def pick(kind: str, read, backup):
        for value in tagged.get(kind, []):
            if kind in ("price", "order") and cut_number(value):
                continue
            if (result := read(value)) is not None:
                used.append(kind)
                return result
        return backup() if use_rules else None

    order = pick("order", _order, lambda: matcher.order_id(text))
    category = pick("category", lambda v: matcher.category(v, categories), lambda: matcher.category(text, categories))
    budget = pick("price", _amount, lambda: matcher.price_limit(text))

    product, choices = names.resolve(text, category) if use_rules else (None, [])
    for value in tagged.get("product", []):
        named, similar = names.resolve(value, category)
        if not (named or similar):
            continue  # the tagged words identify nothing: keep what the rules found
        # The whole message may settle which of the model's candidates is meant ("F75 ... Pro").
        if not named and product is not None and product in similar:
            break
        product, choices = named, similar
        used.append("product")
        break
    return Details(product, choices, category, budget, order, tuple(used))
