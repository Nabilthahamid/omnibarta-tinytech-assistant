"""Conversation control: decide what to do with each message and answer from shop facts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from omnibarta.catalog import Product
from omnibarta.chat import advisor as advice
from omnibarta.chat import details, matcher
from omnibarta.chat.tools import Shop
from omnibarta.chat import responder as r
from omnibarta.text.model import Understanding
from omnibarta.vision.search import ImageResult

_YES = {"yes", "y", "yeah", "yep", "sure", "confirm", "ok", "okay", "ha", "haa", "hae", "hya", "hyan", "ji", "jee",
        "koren", "koro", "হ্যাঁ", "হ্যা", "জি", "জ্বি", "হুম", "করুন", "করেন", "ঠিক"}  # fmt: skip
_NO = {"no", "nope", "n", "na", "nah", "never", "dont", "thak", "lagbe na", "না", "থাক", "নাহ"}
_ORDINAL = {"1": 0, "2": 1, "3": 2, "১": 0, "২": 1, "৩": 2, "first": 0, "second": 1, "third": 2,
            "prothom": 0, "ditiyo": 1, "tritiyo": 2, "প্রথম": 0, "দ্বিতীয়": 1, "তৃতীয়": 2}  # fmt: skip
_PRODUCT_INTENTS = ("price", "stock", "product_details")
# A clear question about these is answered as asked, even if product types are named in it.
_NOT_ADVICE = ("return_policy", "warranty", "delivery", "order_status", "cancel_order", "contact_human", "complaint",
               "payment", "discount")  # fmt: skip
_AND = re.compile(r"\s+(?:and|ar|r|ebong|এবং|আর|ও)\s+|\s*[;&+]\s*|,\s+")
LOW_CONFIDENCE = 0.45
# "switch lagbe" asks for goods; the same "lagbe" with "order" or "na" can mean a cancellation.
_WANT = re.compile(r"lagbe|\bchai\b|dorkar|kinbo|kinte|\bnibo\b|\bneed\b|\bwant\b|\bbuy\b|লাগবে|চাই|দরকার|কিনব|কিনতে|নিব")
_ORDER_WORDS = re.compile(r"order|অর্ডার|parcel|পার্সেল|cancel|ক্যান্সেল|ক্যানসেল|batil|বাতিল")
_NOT_WANTED = re.compile(r"lagbe ?na|chai ?na|dorkar ?(nai|nei)|লাগবে না|চাই না|দরকার (নেই|নাই)|don.?t (want|need)|do not (want|need)")
# Computer goods customers ask for that the shop's catalog has no type for.
_NOT_SOLD = {
    "monitor": r"\bmonitors?\b|মনিটর", "laptop": r"\blaptops?\b|ল্যাপটপ", "processor": r"\bprocessors?\b|\bcpu\b|প্রসেসর",
    "graphics card": r"graphics? ?cards?|\bgpu\b|গ্রাফিক্স কার্ড", "RAM": r"\bram\b|র‍্যাম|র্যাম",
    "motherboard": r"mother ?boards?|মাদারবোর্ড", "SSD": r"\bssd\b|\bhdd\b|hard ?disk", "router": r"\brouters?\b|রাউটার",
    "printer": r"\bprinters?\b|প্রিন্টার", "webcam": r"web ?cams?|ওয়েবক্যাম", "casing": r"\bcasing\b|কেসিং",
}  # fmt: skip


@dataclass
class Session:
    customer: str = "demo"
    product_id: int | None = None  # the product being discussed
    choices: list[int] = field(default_factory=list)
    pending_intent: str | None = None  # waiting for a product or an order number
    confirm_order: str | None = None
    misses: int = 0
    need: advice.Need | None = None  # a set being put together
    history: list[str] = field(default_factory=list)


@dataclass
class Reply:
    text: str
    products: list[dict] = field(default_factory=list)
    intent: str = ""
    handover: bool = False
    rewrite: bool = False  # one plain fact: the reply model may reword it
    name: str | None = None  # a product name the rewording must keep


class DialogueManager:
    def __init__(self, shop: Shop, categories: dict[str, list[str]], faq=None, escalation=None) -> None:
        """``faq`` answers shop questions the intents miss; ``escalation(text)`` flags urgent messages."""
        self.shop, self.categories = shop, categories
        self.faq, self.escalation = faq, escalation
        self.matcher = matcher.ProductMatcher(shop.products)
        self.advisor = advice.Advisor(shop.products, categories)

    # ------------------------------------------------------------------ helpers
    def contact(self) -> str:
        c = self.shop.policies.get("contact", {})
        return ", ".join(f"{k}: {v}" for k, v in c.items() if k in ("hotline", "email", "whatsapp"))

    def _products(self, session: Session, intent: str, products: list[Product], lang: str, lead: str) -> Reply:
        session.choices = [p.product_id for p in products]
        listing = "\n".join(
            f"{r.number(i, lang)}. {p.name} — {r.price_text(p, lang)}" for i, p in enumerate(products, start=1)
        )
        return Reply(f"{lead}\n{listing}", [r.card(p) for p in products], intent)

    def _about(self, session: Session, intent: str, product: Product, lang: str, wanted_colour: str | None) -> Reply:
        session.product_id, session.choices, session.pending_intent = product.product_id, [], None
        if intent == "price":
            text = r.say("price", lang, name=product.name, price=r.price_text(product, lang))
            text += " " + r.say("in_stock" if product.in_stock else "out_stock", lang)
        elif intent == "stock":
            text = f"{product.name}\n" + r.say("in_stock" if product.in_stock else "out_stock", lang)
            options = r.option_names(product, in_stock_only=True)
            if wanted_colour and product.variations:
                have = any(wanted_colour in o.lower().replace("gray", "grey") for o in options)
                text += " " + r.say("colour_yes" if have else "colour_no", lang, colour=wanted_colour.title())
            if options:
                text += "\n" + r.say("colours", lang, list=", ".join(options[:8]))
        else:
            text = r.product_details(product, lang)
        single = intent in ("price", "stock") and text.count("\n") <= 1  # longer lists stay as written
        return Reply(text, [r.card(product)], intent, rewrite=single, name=product.name if single else None)

    def _advice(self, session: Session, result: tuple[str, list[Product]]) -> Reply:
        text, products = result
        session.choices = [p.product_id for p in products]
        session.pending_intent, session.misses = None, 0
        return Reply(text, [r.card(p) for p in products], "recommendation")

    def _follow_advice(self, session: Session, text: str, intent: str, confidence: float) -> Reply | None:
        """An answer to the advisor's question, or a change to its suggestion."""
        need = session.need
        if need is None:
            return None
        other = intent in _NOT_ADVICE and confidence >= 0.8
        if need.asked:
            if self.advisor.cancels(text):
                session.need = None
                return Reply(r.say("advice_stopped", need.language), [], "recommendation")
            before = set(need.known)
            if other:  # a different question: answer it, unless it also answers ours
                self.advisor._read(need, text, bare=False)
                if need.known == before:
                    session.need = None
                    return None
                return self._advice(session, self.advisor._next(need))
            result = self.advisor.answer(need, text)
        elif need.picks and not (other and intent != "cancel_order"):
            result = self.advisor.adjust(need, text)
        else:
            return None
        return None if result is None else self._advice(session, result)

    def _several(self, session: Session, text: str, intent: str, lang: str) -> Reply | None:
        """'price of A and B': two or more products named in one message."""
        found: list[list[Product]] = []
        for part in _AND.split(text):
            product, choices = self.matcher.resolve(part, matcher.category(part, self.categories))
            group = [product] if product else choices[:2]
            if group and not any(p in earlier for earlier in found for p in group):
                found.append(group)
        if len(found) < 2:
            return None
        products = [p for group in found for p in group]
        session.choices, session.pending_intent = [p.product_id for p in products], None
        listing = "\n".join(
            f"{r.number(i, lang)}. {p.name} — {r.price_text(p, lang)} {r.say('in_stock' if p.in_stock else 'out_stock', lang)}"
            for i, p in enumerate(products, start=1)
        )
        return Reply(f"{r.say('several', lang)}\n{listing}", [r.card(p) for p in products], intent)

    def _not_sold(self, text: str) -> str | None:
        """The name of a computer item asked for that the catalog has no type for."""
        types = " ".join(c.lower() for p in self.shop.products for c in p.categories)
        return next((item for item, pattern in _NOT_SOLD.items()
                     if re.search(pattern, text) and not re.search(pattern, types)), None)  # fmt: skip

    def _handover(self, session: Session, intent: str, lang: str, key: str, reason: str) -> Reply:
        ticket = self.shop.ticket(session.customer, reason, "\n".join(session.history[-6:]))
        session.misses, session.pending_intent = 0, None
        return Reply(r.say(key, lang, ticket=ticket, contact=self.contact()), [], intent, handover=True)

    # ------------------------------------------------------------------ main
    def handle(self, session: Session, text: str, understanding: Understanding | None, language: str,
               image: ImageResult | None = None) -> Reply:  # fmt: skip
        session.history.append(f"Customer: {text}" if text else "Customer: [photo]")
        reply = self._decide(session, text.strip(), understanding, language, image)
        session.history = [*session.history, f"Assistant: {reply.text[:300]}"][-20:]
        return reply

    def _decide(self, session: Session, text: str, nlu: Understanding | None, lang: str,
                image: ImageResult | None) -> Reply:  # fmt: skip
        words = [w.strip(".,!?।") for w in text.lower().split()]

        # 1. A cancellation waits for a clear yes or no; nothing else can trigger it.
        if session.confirm_order and not image:
            order = session.confirm_order
            said_no = any(w in _NO for w in words) or text.lower() in _NO
            said_yes = 0 < len(words) <= 4 and any(w in _YES for w in words)
            if said_no:
                session.confirm_order = None
                return Reply(r.say("kept", lang), [], "cancel_order")
            if said_yes:
                session.confirm_order = None
                if self.shop.cancel(session.customer, order):
                    return Reply(r.say("cancelled", lang, order=order), [], "cancel_order")
                return Reply(r.say("order_unknown", lang, order=order), [], "cancel_order")
            if nlu is None or nlu.confidence < 0.8 or nlu.intent in ("cancel_order", "out_of_scope"):
                return Reply(r.say("yes_or_no", lang), [], "cancel_order")
            session.confirm_order = None  # a clearly different question: drop the cancellation

        # 2. A photo: the image decides which product; the words decide what to say about it.
        if image is not None:
            wanted = nlu.intent if nlu and text and nlu.intent in _PRODUCT_INTENTS else "product_details"
            found = [self.shop.by_id[i] for i, _ in image.candidates if i in self.shop.by_id]
            if image.decision == "match" and found:
                reply = self._about(session, wanted, found[0], lang, matcher.colour(text))
                reply.text = r.say("photo_match", lang) + "\n" + reply.text
                return reply
            if image.decision == "ambiguous" and found:
                session.pending_intent = wanted
                return self._products(session, "image_search", found[:3], lang, r.say("photo_choices", lang))
            return Reply(r.say("photo_none", lang), [], "image_search")

        # 3. Picking from a list that was just shown.
        if session.choices and len(words) <= 3:
            position = next((_ORDINAL[w] for w in words if w in _ORDINAL), None)
            if position is not None and position < len(session.choices):
                product = self.shop.by_id[session.choices[position]]
                intent = session.pending_intent or "product_details"
                if nlu and nlu.intent in _PRODUCT_INTENTS and len(words) > 1:
                    intent = nlu.intent
                return self._about(session, intent, product, lang, None)

        intent, confidence = (nlu.intent, nlu.confidence) if nlu else ("out_of_scope", 0.0)
        # The model's detail tags first, the programmed rules as backup.
        found = details.extract(text, nlu.slots if nlu else [], self.matcher, self.categories)
        order, category, budget = found.order, found.category, found.budget
        wanted_colour = matcher.colour(text)
        product, choices = found.product, found.choices
        named = advice.categories_in(text, self.categories)

        # A message that names goods, and says nothing about an order, is about the goods.
        low = text.lower()
        if (named or product or choices) and not order and not _ORDER_WORDS.search(low) and not _NOT_WANTED.search(low):
            misread = intent in ("cancel_order", "order_status")
            unsure = (confidence < LOW_CONFIDENCE or intent == "out_of_scope") and _WANT.search(low)
            if misread or unsure:
                intent, confidence = ("product_details" if product or choices else "product_search"), 1.0
                category = category or (named[0] if named else None)
                session.pending_intent = None
        lead = "closest" if self.matcher.unknown_model(text) else "choose"
        if product and lead == "closest":  # a similar product is not the one that was asked for
            product, choices = None, [product]

        # A bare order number answers the question that asked for it.
        if order and session.pending_intent in ("order_status", "cancel_order") and intent not in ("order_status", "cancel_order"):
            intent, confidence = session.pending_intent, 1.0
        # Naming a product (or answering "which product?") is clear even when the model is not.
        if (product or choices) and (confidence < LOW_CONFIDENCE or intent in ("out_of_scope", "greet", "thanks")):
            waiting = session.pending_intent if session.pending_intent in _PRODUCT_INTENTS else "product_details"
            intent, confidence = waiting, 1.0
        # "mouse under 1500" is a search even if the model is unsure.
        if category and budget and not product and intent not in ("order_status", "cancel_order", "complaint"):
            intent, confidence = "product_search", 1.0

        # A short reply such as "gaming" or "5000" keeps the language the conversation started in.
        advising = session.need is not None and session.need.asked is not None
        if session.need is not None and len(words) > 3 and lang != session.need.language:
            session.need.language = lang
        if advising:
            lang = session.need.language

        # A shop rule or contact detail that answers an unclear question.
        answer = None
        if self.faq and text and not (product or choices) and (confidence < LOW_CONFIDENCE or intent == "out_of_scope"):
            answer = self.faq.answer(text, lang)

        # Urgent messages go to a person. The classifier alone never overrules a clear question or an answer.
        reason = self.escalation(text) if self.escalation and text else None
        if reason == "classifier" and (advising or answer or product or choices
                                       or (confidence >= 0.9 and intent != "out_of_scope")):
            reason = None
        if reason and (reason == "safety" or intent not in ("complaint", "contact_human")):
            key = "safety" if reason == "safety" else "complaint"
            return self._handover(session, "complaint", lang, key, f"urgent: {reason}")

        if reply := self._follow_advice(session, text, intent, confidence):
            return reply
        setup = advice.is_setup(text)
        clear_other = intent in _NOT_ADVICE and confidence >= 0.8
        if not (named or product or clear_other) and (item := self._not_sold(low)):
            return Reply(r.say("not_sold", lang, item=item, contact=self.contact()), [], "product_search")
        if setup and intent not in ("order_status", "cancel_order", "complaint"):
            session.need, body, found = self.advisor.start(text, lang)
            return self._advice(session, (body, found))
        if not clear_other:
            if intent in (*_PRODUCT_INTENTS, "product_search") and (reply := self._several(session, text, intent, lang)):
                return reply
            if not (product or choices) and (len(named) >= 2 or (named and advice.wants_advice(text))):
                budget_given = advice.budget_in(text) is not None
                if budget_given or advice.wants_advice(text):
                    session.need, body, found = self.advisor.start(text, lang)
                    return self._advice(session, (body, found))
                groups = [(c, self.shop.search(c, None, limit=2)) for c in named]
                found = [p for _, items in groups for p in items]
                if found:
                    return self._products(session, "product_search", found, lang, r.say("found", lang))

        if answer:
            session.misses = 0
            return Reply(answer, [], "faq")

        if confidence < LOW_CONFIDENCE:
            session.misses += 1
            if session.misses >= 2:
                return self._handover(session, "contact_human", lang, "human", "not understood twice")
            return Reply(r.say("clarify", lang), [], "clarify")
        if intent != "out_of_scope":
            session.misses = 0

        policies = self.shop.policies
        if intent in ("greet", "thanks", "out_of_scope"):
            return Reply(r.say(intent, lang), [], intent)
        if intent == "return_policy":
            days = r.number(policies["return_period_days"], lang)
            return Reply(r.say(intent, lang, days=days), [], intent, rewrite=True)
        if intent == "warranty":
            years = r.number(policies["warranty_period_years"], lang)
            return Reply(r.say(intent, lang, years=years), [], intent, rewrite=True)
        if intent == "delivery":
            charge = policies["delivery_charge_bdt"]
            days = r.number(policies["delivery_time_days"], lang)
            area = matcher.delivery_area(text)
            if area:
                amount = r.money(charge[f"{area}_dhaka"], lang)
                return Reply(r.say(f"delivery_{area}", lang, charge=amount, days=days), [], intent, rewrite=True)
            return Reply(r.say("delivery_both", lang, inside=r.money(charge["inside_dhaka"], lang),
                               outside=r.money(charge["outside_dhaka"], lang), days=days), [], intent, rewrite=True)  # fmt: skip
        if intent in ("payment", "discount"):
            return Reply(r.say(intent, lang, contact=self.contact()), [], intent)
        if intent == "contact_human":
            return self._handover(session, intent, lang, "human", "customer asked for a person")
        if intent == "complaint":
            return self._handover(session, intent, lang, "complaint", "complaint")

        if intent in ("order_status", "cancel_order"):
            if session.customer == "guest":
                return Reply(r.say("sign_in", lang, contact=self.contact()), [], intent)
            if not order:
                session.pending_intent = intent
                return Reply(r.say("ask_order", lang), [], intent)
            session.pending_intent = None
            record = self.shop.order(session.customer, order)
            if record is None:
                return Reply(r.say("order_unknown", lang, order=order), [], intent)
            status = r.STATUS[record.status][r.reply_language(lang)]
            if intent == "order_status":
                return Reply(r.say("order_status", lang, order=order, item=record.item,
                                   total=r.money(record.total_bdt, lang), status=status), [], intent,
                             rewrite=True, name=record.item)  # fmt: skip
            if record.status != "processing":
                return Reply(r.say("cannot_cancel", lang, order=order, status=status, contact=self.contact()), [], intent)
            session.confirm_order = order
            return Reply(r.say("confirm_cancel", lang, order=order, item=record.item), [], intent)

        if intent == "product_search" or (intent in _PRODUCT_INTENTS and category and not product and not choices):
            if category is None and budget is None:
                if product:
                    return self._about(session, "product_details", product, lang, wanted_colour)
                if choices:
                    return self._products(session, intent, choices, lang, r.say(lead, lang))
                return Reply(r.say("ask_category", lang), [], "product_search")
            found = self.shop.search(category, budget)
            if not found:
                return Reply(r.say("none_found", lang), [], "product_search")
            session.pending_intent = None
            return self._products(session, "product_search", found, lang, r.say("found", lang))

        # price, stock or details of one product
        if product:
            return self._about(session, intent, product, lang, wanted_colour)
        if choices:
            session.pending_intent = intent
            return self._products(session, intent, choices, lang, r.say(lead, lang))
        if session.product_id in self.shop.by_id and not re.search(r"[a-z]+\d|\d+[a-z]+", matcher.normalise(text)):
            return self._about(session, intent, self.shop.by_id[session.product_id], lang, wanted_colour)
        session.pending_intent = intent
        return Reply(r.say("ask_product", lang), [], intent)
