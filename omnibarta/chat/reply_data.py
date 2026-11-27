"""Training examples for the reply model: (customer message, facts, friendly reply).

Facts are built with the assistant's own templates, so training matches what it sends. The
target replies are developer-written variations; they are not human-checked chat logs.
Products are split into train and test groups, so test products are never seen in training.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from omnibarta.text.examples import Example, short_name
from omnibarta.chat import responder as r

OPENERS = {
    "en": ["Sure! ", "Happy to help. ", "Thanks for asking. ", "Of course. ", ""],
    "bn": ["অবশ্যই! ", "জানাচ্ছি। ", "প্রশ্নের জন্য ধন্যবাদ। ", "জি, বলছি। ", ""],
    "banglish": ["Obosshoi! ", "Janacchi. ", "Proshner jonno dhonnobad. ", "Ji, bolchi. ", ""],
}
CLOSERS = {
    "en": [" Anything else I can help with?", " Let me know if you have more questions.", " Thank you!", ""],
    "bn": [" আর কিছু জানতে চান?", " আরও প্রশ্ন থাকলে বলুন।", " ধন্যবাদ!", ""],
    "banglish": [" Ar kichu jante chan?", " Aro proshno thakle bolun.", " Dhonnobad!", ""],
}
# {stock} and {status} keep their exact wording: the fact check depends on it.
VARIANTS = {
    "price": {"en": ["The price of {name} is {price}. {stock}", "{name} is available at {price}. {stock}"],
              "bn": ["{name} পাবেন {price} টাকায়। {stock}", "{name} এর বর্তমান দাম {price}। {stock}"],
              "banglish": ["{name} paben {price} takay. {stock}", "{name} er ekhonkar dam {price}. {stock}"]},
    "stock": {"en": ["About {name}: {stock}", "I checked {name}. {stock}"],
              "bn": ["{name} সম্পর্কে: {stock}", "{name} দেখে নিলাম। {stock}"],
              "banglish": ["{name} er bepare: {stock}", "{name} check korlam. {stock}"]},
    "return_policy": {"en": ["You have {days} days to return it, with the bill and the original box.",
                             "Returns are accepted within {days} days. Bring the bill and the original box."],
                      "bn": ["বিল ও আসল বক্সসহ {days} দিনের মধ্যে ফেরত দিতে পারবেন।", "ফেরত নেওয়া হয় {days} দিনের মধ্যে। বিল আর আসল বক্স আনবেন।"],
                      "banglish": ["Bill ar original box soho {days} diner moddhe ferot dite parben.",
                                   "Return neya hoy {days} diner moddhe. Bill ar original box anben."]},
    "warranty": {"en": ["You get a {years} year warranty on every product.", "All our products carry a {years} year warranty."],
                 "bn": ["প্রতিটি পণ্যে পাচ্ছেন {years} বছরের ওয়ারেন্টি।", "আমাদের সব পণ্যের ওয়ারেন্টি {years} বছর।"],
                 "banglish": ["Protita product e pacchen {years} bochorer warranty.", "Amader shob product er warranty {years} bochor."]},
    "delivery_inside": {"en": ["Inside Dhaka the delivery charge is {charge}, and it arrives in {days} days."],
                        "bn": ["ঢাকার ভিতরে চার্জ {charge}, পৌঁছাবে {days} দিনে।"],
                        "banglish": ["Dhakar vitore charge {charge}, pouchabe {days} dine."]},
    "delivery_outside": {"en": ["Outside Dhaka the delivery charge is {charge}. Our usual delivery time is {days} days."],
                         "bn": ["ঢাকার বাইরে চার্জ {charge}। সাধারণত {days} দিনে পৌঁছায়।"],
                         "banglish": ["Dhakar baire charge {charge}. Sadharonoto {days} dine pouchay."]},
    "delivery_both": {"en": ["Inside Dhaka delivery is {inside}, outside Dhaka {outside}, within {days} days."],
                      "bn": ["ঢাকার ভিতরে {inside}, বাইরে {outside}, সময় {days} দিন।"],
                      "banglish": ["Dhakar vitore {inside}, baire {outside}, somoy {days} din."]},
    "order_status": {"en": ["I checked: order {order} for {item} ({total}) is {status}."],
                     "bn": ["দেখে নিলাম: {item} এর অর্ডার {order} ({total}) {status}।"],
                     "banglish": ["Check korlam: {item} er order {order} ({total}) {status}."]},
}  # fmt: skip
_INTENT = {"delivery_inside": "delivery", "delivery_outside": "delivery", "delivery_both": "delivery"}


@dataclass
class ReplyExample:
    question: str
    facts: str
    target: str
    language: str
    key: str
    name: str | None = None


def build(products: list, questions: list[Example], count: int, seed: int) -> list[ReplyExample]:
    """``count`` examples spread evenly over reply types and languages."""
    rng = random.Random(seed)
    pools: dict[tuple, list[str]] = {}
    for q in questions:
        pools.setdefault((q.intent, q.language), []).append(q.text)
    combos = [(key, lang) for key in VARIANTS for lang in ("en", "bn", "banglish")]
    out = []
    for i in range(count):
        key, lang = combos[i % len(combos)]
        product = rng.choice(products)
        stock = r.say("in_stock" if product.in_stock else "out_stock", lang)
        n = lambda value: r.number(value, lang)
        values: dict[str, str] = {}
        name = None
        if key in ("price", "stock"):
            name = product.name
            values = {"name": name, "price": r.price_text(product, lang), "stock": stock}
            facts = (r.say("price", lang, name=name, price=values["price"]) + " " + stock
                     if key == "price" else f"{name}\n{stock}")  # fmt: skip
        elif key == "order_status":
            status = rng.choice(list(r.STATUS.values()))[lang]
            name = short_name(product.name)
            values = {"order": f"TT-{rng.randint(1000, 999999)}", "item": name,
                      "total": r.money(product.price_bdt, lang), "status": status}  # fmt: skip
            facts = r.say(key, lang, **values)
        else:
            values = {"days": n(rng.randint(1, 7)), "years": n(rng.randint(1, 3)), "charge": r.money(rng.randrange(40, 250, 10), lang),
                      "inside": r.money(rng.randrange(40, 100, 10), lang), "outside": r.money(rng.randrange(100, 250, 10), lang)}  # fmt: skip
            facts = r.say(key, lang, **values)
        asked = pools.get((_INTENT.get(key, key), lang)) or [key.replace("_", " ")]
        question = rng.choice(asked)
        target = rng.choice(OPENERS[lang]) + rng.choice(VARIANTS[key][lang]).format(**values) + rng.choice(CLOSERS[lang])
        out.append(ReplyExample(question, facts, target, lang, key, name))
    return out
