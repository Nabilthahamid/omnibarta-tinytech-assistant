"""Which product does the customer mean, and which type, budget, area, colour or order?"""

from __future__ import annotations

import math
import re
from collections import Counter

from rapidfuzz import fuzz

from omnibarta.catalog import Product

_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_TOKEN = re.compile(r"[a-z0-9]+")
# Words that describe many products and so cannot identify one.
_GENERIC = set("""gaming wireless wired mechanical keyboard mouse gamepad controller headphone headset keycap keycaps key
keys switch switches pad mousepad mode dual tri rgb bluetooth speaker earbuds earphone with and the for of pro max plus
multi platform usb set edition design multiple black white blue red pink type double shot profile cherry side printed
through shine pbt new special game keyboards mice a an is are do you have show me price details of to in on it this that
er ki ta te e ache koto dam den bolo bolen vai please plz want need buy
delivery charge charges fee shipping courier warranty guarantee return refund exchange order status cancel stock
available offer discount coupon payment pay cash bkash nagad shop store product products item model colour color
kothay kobe lagbe jabe dekhan dekhao koren taka tk under below budget
pc computer desktop laptop build setup combo full suggest suggestion recommend best good valo bhalo ekta akta duita
ama amake amk amar ar dau dao daw den din chai nibo kon konta office gaming use work typing student wired jonno""".split())
_BANGLA_BRANDS = {"ফ্যানটেক": "fantech", "ফ্যান্টেক": "fantech", "রেজার": "razer", "লজিটেক": "logitech",
                  "আজাজ": "ajazz", "অউলা": "aula", "আউলা": "aula", "গেমসার": "gamesir", "চেরি": "cherry",
                  "গ্র্যাভাস্টার": "gravastar", "হাইপারএক্স": "hyperx", "জেডেল": "jedel"}  # fmt: skip
COLOURS = {"black": ["black", "kalo", "কালো", "ব্ল্যাক"], "white": ["white", "sada", "সাদা", "হোয়াইট"],
           "blue": ["blue", "nil", "নীল", "ব্লু"], "red": ["red", "lal", "লাল", "রেড"],
           "pink": ["pink", "golapi", "গোলাপি", "পিংক"], "green": ["green", "shobuj", "সবুজ"],
           "grey": ["grey", "gray", "ধূসর"], "purple": ["purple", "beguni", "বেগুনি"]}  # fmt: skip


def normalise(text: str) -> str:
    text = text.translate(_DIGITS).lower()
    for bangla, latin in _BANGLA_BRANDS.items():
        text = text.replace(bangla, f" {latin} ")
    return text


def order_id(text: str) -> str | None:
    """'TT-1001', 'tt 1001' or '#1001' become 'TT-1001'."""
    found = re.search(r"(?:\btt[\s\-]?|#)(\d{3,8})\b", normalise(text))
    if not found:
        found = re.search(r"(?:order|অর্ডার)\D{0,14}?(\d{4,8})\b", normalise(text))
    return f"TT-{found.group(1)}" if found else None


def price_limit(text: str) -> float | None:
    t = normalise(text)
    number = r"(\d[\d,]{1,6}|\d(?=\s*k))\s*(k)?\s*(?:taka|tk|bdt|৳|টাকা|টাকার|takar)?\s*"
    patterns = [
        rf"(?:under|below|within|less than|max|upto|up to|budget(?: is| of)?)\s*(?:৳|tk)?\s*{number}",
        rf"{number}(?:er |এর )?(?:moddhe|modhe|vitore|bhitore|niche|nice|মধ্যে|মধ্যেই|ভেতরে|ভিতরে|নিচে|কমে|under|below|budget|বাজেট)",
    ]
    for pattern in patterns:
        if found := re.search(pattern, t):
            return float(found.group(1).replace(",", "")) * (1000 if found.group(2) else 1)
    return None


def delivery_area(text: str) -> str | None:
    t = normalise(text)
    outside = r"outside dhaka|dhakar baire|dhaka r baire|ঢাকার বাইরে|ঢাকা র বাইরে|chittagong|chattogram|sylhet|khulna|rajshahi|barisal|barishal|rangpur|mymensingh|comilla|cumilla|bogura|jessore|চট্টগ্রাম|সিলেট|খুলনা|রাজশাহী|বরিশাল|রংপুর|ময়মনসিংহ|কুমিল্লা"
    if re.search(outside, t):
        return "outside"
    if re.search(r"inside dhaka|in dhaka|dhakar vitore|dhakar bhitore|dhaka te|dhakay|ঢাকার ভিতরে|ঢাকার ভেতরে|ঢাকায়|ঢাকাতে|\bdhaka\b|ঢাকা", t):
        return "inside"
    return None


def colour(text: str) -> str | None:
    t = f" {normalise(text)} "
    for name, words in COLOURS.items():
        if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", t) for w in words):
            return name
    return None


def category(text: str, categories: dict[str, list[str]]) -> str | None:
    """The catalog category named in the text; the longest matching word wins."""
    t = normalise(text)
    best, size = None, 0
    for name, words in categories.items():
        for word in words:
            pattern = rf"(?<![a-z]){re.escape(word)}(?:s|es)?(?![a-z])" if word.isascii() else re.escape(word)
            if len(word) > size and re.search(pattern, t):
                best, size = name, len(word)
    return best


class ProductMatcher:
    """Weighted word overlap: rare words such as brands and model numbers decide."""

    def __init__(self, products: list[Product]) -> None:
        self.products = {p.product_id: p for p in products}
        self.tokens = {p.product_id: self._tokens(p.name) | self._tokens(" ".join(p.brands)) for p in products}
        counts = Counter(t for tokens in self.tokens.values() for t in tokens)
        self.weight = {t: math.log((len(products) + 1) / (n + 0.5)) for t, n in counts.items()}
        # how much naming evidence is needed; smaller catalogs have smaller word weights
        self.needed = min(2.0, 0.3 * math.log(len(products) + 1))

    @staticmethod
    def _tokens(text: str) -> set[str]:
        words = _TOKEN.findall(normalise(text))
        # "MP 80" and "mp80" should meet: add each neighbouring letters+digits pair joined.
        joined = {a + b for a, b in zip(words, words[1:]) if len(a) <= 4 and b[0].isdigit() and a.isalpha()}
        return set(words) | joined

    def _hit(self, word: str, names: set[str]) -> float:
        if word in names:
            return self.weight.get(word, 0.0)
        if len(word) >= 5 and word.isalpha():  # spelling mistakes in long words
            for name in names:
                if len(name) >= 5 and fuzz.ratio(word, name) >= 82:
                    return 0.8 * self.weight.get(name, 0.0)
        return 0.0

    def find(self, text: str, limit: int = 5) -> list[tuple[Product, float]]:
        """Products the text names, best first; empty if nothing identifying is mentioned."""
        words = {w for w in self._tokens(text) if w not in _GENERIC and (len(w) > 1)}
        if not words:
            return []
        every = self._tokens(text)
        scored = []
        for pid, names in self.tokens.items():
            identifying = sum(self._hit(w, names) for w in words)
            if identifying < self.needed:  # a lone common word is not a product name
                continue
            support = 0.15 * sum(self.weight.get(w, 0.0) for w in every & names & _GENERIC)
            coverage = len(every & names) / max(1, len(names))
            scored.append((pid, identifying + support + 0.5 * coverage))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return [(self.products[pid], score) for pid, score in scored[:limit]]

    def unknown_model(self, text: str) -> bool:
        """The text names a model code (such as 'xd7') that no product has."""
        codes = re.findall(r"\b(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]{3,}\b", normalise(text))
        units = r"\d+(k|tk|taka|takar|bdt|er|hz|ghz|mhz|dpi|mah|mm|cm|gb|ms|din|keys?)|tt\d+"
        return any(c not in self.weight and not re.fullmatch(units, c) for c in codes)

    def resolve(self, text: str, category: str | None = None) -> tuple[Product | None, list[Product]]:
        """``(product, [])`` when one is clearly meant, else ``(None, choices)``.

        A product type named in the text ('mouse') keeps only matches of that type, if any exist.
        """
        found = self.find(text, limit=20 if category else 5)
        if category:
            found = [pair for pair in found if category in pair[0].categories] or found
        if not found:
            return None, []
        top = found[0][1]
        close = [p for p, score in found if score >= top - 0.45]
        return (close[0], []) if len(close) == 1 else (None, close[:3])
