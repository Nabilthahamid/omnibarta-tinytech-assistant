"""Suggest a set of products for a PC setup or for several product types at once.

It asks for what it still needs (budget, use, wireless or wired), picks in-stock products from
the catalog, and lets the customer change, add, remove or cheapen items. "Best match" means
best fit to the stated budget and preferences; it is not a quality test of the products.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from omnibarta.catalog import Product
from omnibarta.chat import matcher
from omnibarta.chat import responder as r

# In the order of importance: when the budget is too small, the last ones are left out first.
SETUP = ("Keyboard", "Mouse", "Headphone", "Mouse Pad")
PRIORITY = ("Keyboard", "Mouse", "Headphone", "Mouse Pad", "Speaker", "Gamepad", "Earbuds", "Keycaps",
            "Keyboard Switches", "Earphone", "Power Adapter")  # fmt: skip
SHARE = {"Keyboard": 0.40, "Mouse": 0.25, "Headphone": 0.28, "Mouse Pad": 0.07, "Speaker": 0.35, "Gamepad": 0.25,
         "Earbuds": 0.25, "Keycaps": 0.15, "Keyboard Switches": 0.05, "Earphone": 0.2, "Power Adapter": 0.2}  # fmt: skip
HAS_CONNECTION = {"Keyboard", "Mouse", "Headphone", "Gamepad"}
NAMES = {  # category -> (Bangla, English/Banglish)
    "Keyboard": ("কিবোর্ড", "Keyboard"), "Mouse": ("মাউস", "Mouse"), "Headphone": ("হেডফোন", "Headphone"),
    "Mouse Pad": ("মাউস প্যাড", "Mouse pad"), "Speaker": ("স্পিকার", "Speaker"), "Gamepad": ("গেমপ্যাড", "Gamepad"),
    "Earbuds": ("ইয়ারবাড", "Earbuds"), "Keycaps": ("কিক্যাপ", "Keycaps"), "Keyboard Switches": ("সুইচ", "Switches"),
    "Earphone": ("ইয়ারফোন", "Earphone"), "Power Adapter": ("চার্জার", "Charger"),
}  # fmt: skip
_SPELLINGS = {"Keyboard": ["kibord", "keybord", "keyboad", "কীবোর্ড"], "Mouse": ["mous", "মাউজ"],
              "Headphone": ["head phone", "hedphone", "হেড ফোন"], "Speaker": ["speaker", "speakers", "স্পিকার"],
              "Mouse Pad": ["mouse-pad", "maus pad"], "Power Adapter": ["charger", "adapter", "চার্জার"]}  # fmt: skip

_BUILD = r"\b(builds?|set ?up|combo|full set)\b|বিল্ড|সেটআপ|সেট আপ|কম্বো|(পিসি|কম্পিউটার).{0,20}(বানা|সাজা)|\b(pc|computer)\b.{0,20}\b(banabo|banate|banaite|sajabo|sajate)\b"
_PC = r"\b(pc|computer|desktop)\b|পিসি|কম্পিউটার"
_ADVICE = r"suggest|sugges|sajes|recommend|\bbest\b|\badvice\b|konta (bhalo|valo|nibo|nebo)|kon ?ta (bhalo|valo)|কোনটা ভালো|কোনটি ভালো|কোনটা নিব|সাজেস্ট|সাজেশন|পরামর্শ"
_GAMING = r"gam(e|ing|er)|গেম"
_OFFICE = r"office|অফিস|\bwork\b|\bkaj\b|কাজ|typing|টাইপ|study|student|porashona|পড়া"
_WIRELESS = r"wire ?less|blue ?tooth|ওয়্যারলেস|ওয়ারলেস|তারবিহীন|তার ছাড়া|ব্লুটুথ|tar chara|without wire"
_WIRED = r"\bwired\b|ওয়্যার্ড|তারসহ|তার সহ|তারযুক্ত|\btar ?wala\b|\bwith wire\b|\bcable\b"
_ANY = r"\bany(thing)?\b|je ?kono|যেকোনো|যে কোনো|\bskip\b|doesn.?t matter|no preference|jani na|জানি না|\bboth\b|duitai|দুটোই|সমস্যা নেই|somossa nai"
_STOP = r"^(cancel|stop|thak|baad dao|bad dao|থাক|বাদ দিন|বাদ দাও|lagbe na|লাগবে না|no thanks)[\s.!।]*$"
_CHANGE = r"change|another|\bother\b|different|arekta|ar ekta|\bonno\b|bodl|palta|পাল্টা|বদল|অন্য|আরেক"
_CHEAPER = r"cheaper|less expensive|kom ?dam|komao|komiye|\bsosta\b|কম দাম|সস্তা|কমান|কমিয়ে|বাজেট কম"
_ADD = r"\badd\b|\bjog\b|include|যোগ|সাথে.{0,15}(দিন|দাও)|\bsathe\b|\balso\b|\bo (dao|den|lagbe)\b"
_REMOVE = r"remove|without|\bbad\b|baad|lagbe ?na|chara|বাদ|ছাড়া|লাগবে ?না|দরকার ?নেই"


@dataclass
class Need:
    categories: list[str]
    language: str = "banglish"
    budget: float | None = None
    limits: dict[str, float] = field(default_factory=dict)  # a budget for one type
    use: str | None = None  # gaming | office
    connection: str | None = None  # wireless | wired
    known: set[str] = field(default_factory=set)  # questions already answered
    asked: str | None = None
    retries: int = 0
    setup: bool = False
    picks: dict[str, int] = field(default_factory=dict)
    seen: set[int] = field(default_factory=set)


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


def categories_in(text: str, categories: dict[str, list[str]]) -> list[str]:
    """Every product type the text names, in the order named; 'mouse pad' is not also 'mouse'."""
    t = matcher.normalise(text)
    words = [(word, name) for name, items in categories.items() for word in items + _SPELLINGS.get(name, [])]
    found: dict[str, int] = {}
    for word, name in sorted(words, key=lambda pair: -len(pair[0])):
        pattern = rf"(?<![a-z]){re.escape(word)}(?:s|es)?(?![a-z])" if word.isascii() else re.escape(word)
        while match := re.search(pattern, t):
            found[name] = min(found.get(name, len(t)), match.start())
            t = t[: match.start()] + " " * (match.end() - match.start()) + t[match.end() :]
    return sorted(found, key=found.get)


def is_setup(text: str) -> bool:
    t = matcher.normalise(text)
    if _has(r"build quality|বিল্ড কোয়ালিটি", t):
        return False
    return _has(_BUILD, t) or (_has(_PC, t) and _has(_ADVICE, t))


def wants_advice(text: str) -> bool:
    return _has(_ADVICE, matcher.normalise(text))


def budget_in(text: str, bare: bool = False) -> float | None:
    """A budget such as 'under 5000' or '5 hazar'; with ``bare`` a lone number counts too."""
    t = matcher.normalise(text).replace(",", "")
    if found := re.search(r"(\d+(?:\.\d+)?)\s*(?:k\b|hazar|hajar|thousand|হাজার)", t):
        return float(found.group(1)) * 1000
    if (limit := matcher.price_limit(text)) is not None:
        return limit
    pattern = r"(?<![a-z\d\-])(\d{3,7})(?![a-z\d\-])" if bare else r"(\d{3,7})\s*(?:taka|tk|bdt|৳|টাকা)|(?:budget|বাজেট)\D{0,12}(\d{3,7})"
    if found := re.search(pattern, t):
        return float(next(g for g in found.groups() if g))
    return None


def category_budgets(text: str, categories: dict[str, list[str]]) -> dict[str, float]:
    """'mouse 800 er moddhe ar keyboard 2000' gives each type its own limit (two or more only)."""
    parts = re.split(r"\s+(?:and|ar|r|ebong|এবং|আর|ও)\s+|\s*[;&+]\s*|,\s+", text)
    limits = {}
    for part in parts:
        named = categories_in(part, categories)
        if len(named) == 1 and (amount := budget_in(part, bare=True)) is not None:
            limits[named[0]] = amount
    return limits if len(limits) >= 2 else {}


def _text_of(product: Product) -> str:
    return f"{product.name} {product.short_description}".lower()


def is_wireless(product: Product) -> bool:
    return _has(r"wire ?less|bluetooth|2\.4\s*g|(tri|dual)[- ]?mode|\btws\b", _text_of(product))


def fits_connection(product: Product, connection: str | None) -> bool:
    if connection == "wireless":
        return is_wireless(product)
    if connection == "wired":
        return not is_wireless(product) or _has(r"\bwired\b|tri[- ]?mode", _text_of(product))
    return True


def use_score(product: Product, use: str | None) -> int:
    gaming = "gaming" in _text_of(product)
    if use == "gaming":
        return int(gaming)
    if use == "office":
        return int(not gaming or _has(r"office|silent|quiet", _text_of(product)))
    return 0


class Advisor:
    def __init__(self, products: list[Product], categories: dict[str, list[str]]) -> None:
        self.categories = categories
        self.products = [p for p in products if p.in_stock and p.price_bdt > 0]
        self.by_id = {p.product_id: p for p in products}

    # ------------------------------------------------------------- conversation
    def start(self, text: str, language: str) -> tuple[Need, str, list[Product]]:
        """Begin a recommendation from the first message; returns the next question or the result."""
        named = categories_in(text, self.categories)
        setup = is_setup(text)
        if setup and len(named) <= 1 and _has(_ADD, matcher.normalise(text)):
            named = [*SETUP, *named]
        need = Need(list(dict.fromkeys(named or SETUP)), language, setup=setup)
        need.limits = category_budgets(text, self.categories)
        self._read(need, text, bare=False)
        if need.limits:
            need.budget = None
            need.known.add("budget")
        lead = [r.say("setup_scope", language)] if setup else []
        # Several types with a budget is already a clear request: answer without more questions.
        if not setup and not wants_advice(text) and len(need.categories) > 1 and "budget" in need.known:
            need.known |= {"use", "connection"}
        body, products = self._next(need)
        return need, "\n".join([*lead, body]), products

    def answer(self, need: Need, text: str) -> tuple[str, list[Product]] | None:
        """Use a reply to the pending question. ``None``: this was not an answer."""
        before = set(need.known)
        asked = need.asked
        self._read(need, text, bare=asked == "budget")
        if _has(_ANY, matcher.normalise(text)) and asked:
            need.known.add(asked)
        added = [c for c in categories_in(text, self.categories) if c not in need.categories]
        need.categories += added
        if need.known == before and not added:
            if need.retries == 0:
                need.retries = 1
                return r.say(f"ask_{asked}", need.language), []
            need.known.add(asked)  # asked twice: carry on without it
        need.retries = 0
        return self._next(need)

    def adjust(self, need: Need, text: str) -> tuple[str, list[Product]] | None:
        """Change a finished suggestion. ``None`` if the message does not ask for a change."""
        t = matcher.normalise(text)
        named = categories_in(text, self.categories)
        budget = budget_in(text)
        old = [c for c in named if c in need.picks]
        new = [c for c in named if c not in need.picks]
        if _has(_REMOVE, t) and old and len(old) < len(need.picks):
            need.categories = [c for c in need.categories if c not in old]
            need.picks = {c: i for c, i in need.picks.items() if c not in old}  # the rest stays as it was
            return self._describe(need, [], [], [])
        elif _has(_CHANGE, t) and old:
            return self._swap(need, old[0])
        elif _has(_CHEAPER, t) and (not named or old):
            total = sum(self.by_id[i].price_bdt for i in need.picks.values())
            need.budget, need.limits = total * 0.8, {}
            need.known.add("budget")
        elif _has(_ADD, t) and new:
            return self._add(need, new[0])
        elif budget is not None and not named:
            need.budget, need.limits = budget, {}
            need.known.add("budget")
        else:
            return None
        return self._recommend(need)

    @staticmethod
    def cancels(text: str) -> bool:
        return _has(_STOP, matcher.normalise(text).strip())

    # ------------------------------------------------------------- inner steps
    def _read(self, need: Need, text: str, bare: bool) -> None:
        t = matcher.normalise(text)
        if (amount := budget_in(text, bare)) is not None and amount >= 100:
            need.budget = amount
            need.known.add("budget")
        gaming, office = _has(_GAMING, t), _has(_OFFICE, t)
        if gaming or office:
            need.use = "gaming" if gaming else "office"
            need.known.add("use")
        wireless, wired = _has(_WIRELESS, t), _has(_WIRED, t)
        if wireless or wired:
            need.connection = None if wireless and wired else "wireless" if wireless else "wired"
            need.known.add("connection")

    def _next(self, need: Need) -> tuple[str, list[Product]]:
        # A budget below everything on offer is said at once, without more questions.
        prices = [p.price_bdt for c in need.categories for p in self._candidates(need, c)[0]]
        if need.budget is not None and prices and need.budget < min(prices):
            need.asked = "budget"
            need.known.discard("budget")
            category, cheapest = min(((c, p.price_bdt) for c in need.categories for p in self._candidates(need, c)[0]),
                                     key=lambda pair: pair[1])  # fmt: skip
            need.budget = None
            return r.say("too_small", need.language, item=self._label(need, category),
                         price=r.money(cheapest, need.language)), []  # fmt: skip
        questions = ["budget"]
        if set(need.categories) & HAS_CONNECTION:
            questions += ["use", "connection"]
        for question in questions:
            if question not in need.known:
                need.asked = question
                return r.say(f"ask_{question}", need.language), []
        need.asked = None
        return self._recommend(need)

    def _candidates(self, need: Need, category: str) -> tuple[list[Product], bool]:
        """In-stock products of a type that fit the connection; the flag says it had to be ignored."""
        found = [p for p in self.products if category in p.categories]
        if {"Keyboard", "Mouse"} <= set(need.categories):  # a bundle would give the same thing twice
            found = [p for p in found if not _has(r"keyboard\s*(\+|and|&)\s*mouse|\bcombo\b", p.name.lower())]
        if category not in HAS_CONNECTION:
            return found, False
        fitting = [p for p in found if fits_connection(p, need.connection)]
        return (fitting, False) if fitting else (found, bool(found))

    def _recommend(self, need: Need) -> tuple[str, list[Product]]:
        lang = need.language
        label = lambda c: self._label(need, c)
        options, relaxed, missing = {}, [], []
        for category in sorted(need.categories, key=lambda c: PRIORITY.index(c) if c in PRIORITY else 99):
            found, ignored = self._candidates(need, category)
            if category in need.limits:
                found = [p for p in found if p.price_bdt <= need.limits[category]]
            if not found:
                missing.append(category)
                continue
            options[category] = found
            relaxed += [category] if ignored else []
        dropped: list[str] = []
        if need.budget is not None:
            cheapest = lambda: sum(min(p.price_bdt for p in options[c]) for c in options)
            while options and cheapest() > need.budget:
                if len(options) == 1:
                    category, found = next(iter(options.items()))
                    low = min(p.price_bdt for p in found)
                    need.picks = {}
                    return r.say("too_small", lang, item=label(category), price=r.money(low, lang)), []
                last = list(options)[-1]
                dropped.append(last)
                del options[last]
        if not options:
            need.picks = {}
            return r.say("none_found", lang), []

        score = lambda p: use_score(p, need.use)
        chosen: dict[str, Product] = {}
        if need.budget is None:
            for c, found in options.items():
                best = [p for p in found if score(p) == max(map(score, found))]
                if c in need.limits:  # the most that the limit for this type allows
                    chosen[c] = max(best, key=lambda p: p.price_bdt)
                else:  # no budget given: a middle-priced one
                    chosen[c] = sorted(best, key=lambda p: (p.price_bdt, p.product_id))[len(best) // 2]
        else:
            weight = sum(SHARE.get(c, 0.2) for c in options)
            share = {c: need.budget * SHARE.get(c, 0.2) / weight for c in options}
            for c, found in options.items():
                within = [p for p in found if p.price_bdt <= share[c]]
                chosen[c] = (max(within, key=lambda p: (score(p), p.price_bdt)) if within
                             else min(found, key=lambda p: (p.price_bdt, -score(p))))  # fmt: skip
            total = lambda: sum(p.price_bdt for p in chosen.values())
            while total() > need.budget:  # cheapen the item furthest above its share
                movable = [c for c in chosen if any(p.price_bdt < chosen[c].price_bdt for p in options[c])]
                c = max(movable, key=lambda c: chosen[c].price_bdt - share[c])
                lower = [p for p in options[c] if p.price_bdt < chosen[c].price_bdt]
                chosen[c] = max(lower, key=lambda p: (score(p), p.price_bdt))
            for c in chosen:  # spend what is left, most important first, without unbalancing the set
                room = min(chosen[c].price_bdt + need.budget - total(), share[c] * 1.5)
                better = [p for p in options[c] if chosen[c].price_bdt < p.price_bdt <= room and score(p) >= score(chosen[c])]
                if better:
                    chosen[c] = max(better, key=lambda p: (score(p), p.price_bdt))
        need.picks = {c: p.product_id for c, p in chosen.items()}
        need.seen |= set(need.picks.values())
        return self._describe(need, dropped, missing, relaxed)

    def _label(self, need: Need, category: str) -> str:
        return NAMES.get(category, (category, category))[0 if r.reply_language(need.language) == "bn" else 1]

    def _add(self, need: Need, category: str) -> tuple[str, list[Product]]:
        """Add one more type with the money left over; the items already chosen stay."""
        spent = sum(self.by_id[i].price_bdt for i in need.picks.values())
        found = self._candidates(need, category)[0]
        if not found:
            return self._describe(need, [], [category], [])
        room = float("inf") if need.budget is None else need.budget - spent
        within = [p for p in found if p.price_bdt <= room]
        if not within:
            cheapest = min(p.price_bdt for p in found)
            body, products = self._describe(need, [], [], [])
            note = r.say("no_room", need.language, item=self._label(need, category),
                         price=r.money(cheapest, need.language), total=r.money(spent + cheapest, need.language))  # fmt: skip
            return f"{note}\n{body}", products
        best = max(use_score(p, need.use) for p in within)
        fitting = sorted((p for p in within if use_score(p, need.use) == best), key=lambda p: (p.price_bdt, p.product_id))
        pick = fitting[len(fitting) // 2]
        need.categories = list(dict.fromkeys([*need.categories, category]))
        need.picks[category] = pick.product_id
        need.seen.add(pick.product_id)
        return self._describe(need, [], [], [])

    def _swap(self, need: Need, category: str) -> tuple[str, list[Product]]:
        """Another product of one type, keeping the rest and the budget."""
        current = self.by_id[need.picks[category]]
        others = sum(self.by_id[i].price_bdt for c, i in need.picks.items() if c != category)
        room = need.limits.get(category, float("inf") if need.budget is None else need.budget - others)
        found = [p for p in self._candidates(need, category)[0] if p.product_id not in need.seen and p.price_bdt <= room]
        if not found:
            return (r.say("no_other", need.language, item=self._label(need, category)),
                    [self.by_id[i] for i in need.picks.values()])  # fmt: skip
        best = max(found, key=lambda p: (use_score(p, need.use), -abs(p.price_bdt - current.price_bdt)))
        need.picks[category] = best.product_id
        need.seen.add(best.product_id)
        return self._describe(need, [], [], [])

    def _describe(self, need: Need, dropped: list[str], missing: list[str], relaxed: list[str]):
        lang = need.language
        label = lambda c: self._label(need, c)
        products = [self.by_id[i] for i in need.picks.values()]
        total = sum(p.price_bdt for p in products)
        lines = [r.say("set_title", lang)]
        lines += [f"{r.number(n, lang)}. {label(c)}: {self.by_id[i].name} — {r.money(self.by_id[i].price_bdt, lang)}"
                  for n, (c, i) in enumerate(need.picks.items(), start=1)]  # fmt: skip
        lines.append(r.say("set_total", lang, total=r.money(total, lang)))
        if need.budget is not None:
            lines.append(r.say("set_left", lang, left=r.money(need.budget - total, lang), budget=r.money(need.budget, lang)))
        if dropped:
            lines.append(r.say("set_dropped", lang, items=", ".join(map(label, dropped))))
        if missing:
            lines.append(r.say("set_missing", lang, items=", ".join(map(label, missing))))
        if relaxed:
            lines.append(r.say("set_relaxed", lang, items=", ".join(map(label, relaxed))))
        lines.append(r.say("set_hint", lang))
        return "\n".join(lines), products
