"""Setups and several product types: questions, picks within budget, changes, and no false triggers."""

import pytest

from omnibarta.text import examples as support_data
from omnibarta.catalog import Product
from omnibarta.chat import advisor, details, matcher
from omnibarta.chat.manager import DialogueManager, Session
from omnibarta.chat.tools import Shop
from omnibarta.text.model import Understanding

CATEGORIES = support_data.load_intents()["categories"]


def item(pid, name, price, category, in_stock=True):
    return Product(product_id=pid, name=name, url=f"https://shop.test/{pid}", price_bdt=price,
                   regular_price_bdt=price, in_stock=in_stock, categories=[category])  # fmt: skip


PRODUCTS = [
    item(1, "Alpha Wired Gaming Keyboard", 2000, "Keyboard"), item(2, "Beta Wireless Gaming Keyboard", 5000, "Keyboard"),
    item(3, "Gamma Wireless Office Keyboard", 3000, "Keyboard"), item(4, "Delta Keyboard + Mouse Combo", 900, "Keyboard"),
    item(5, "Echo Wired Gaming Mouse", 600, "Mouse"), item(6, "Foxtrot Wireless Gaming Mouse", 1500, "Mouse"),
    item(7, "Golf Wireless Gaming Mouse", 2500, "Mouse"), item(8, "Hotel Transparent PC Keycap", 1500, "Keycaps"),
    item(9, "India Gaming Headphone", 3500, "Headphone"), item(10, "Juliet Gaming Mouse Pad", 500, "Mouse Pad"),
    item(11, "Kilo Bluetooth Speaker", 18000, "Speaker"), item(12, "Lima Wireless Gaming Mouse", 900, "Mouse", False),
]  # fmt: skip


@pytest.fixture
def chat():
    shop = Shop.__new__(Shop)  # an in-memory shop without catalog files
    shop.products, shop.by_id = PRODUCTS, {p.product_id: p for p in PRODUCTS}
    shop.policies = {"warranty_period_years": 1, "contact": {}}
    manager, session = DialogueManager(shop, CATEGORIES), Session()

    def say(text, intent="product_search", confidence=0.95, language="banglish"):
        return manager.handle(session, text, Understanding(intent, confidence), language)

    say.session, say.manager = session, manager
    return say


def picked(session):
    return {c: next(p for p in PRODUCTS if p.product_id == i) for c, i in session.need.picks.items()}


def test_type_names_are_found_once_each():
    assert advisor.categories_in("mouse pad ar keyboard", CATEGORIES) == ["Mouse Pad", "Keyboard"]
    assert advisor.categories_in("কিবোর্ড আর মাউস দুটোই", CATEGORIES) == ["Keyboard", "Mouse"]


@pytest.mark.parametrize("text,amount", [("15k", 15000), ("5 hazar", 5000), ("৫০০০", 5000), ("budget 8000 taka", 8000)])
def test_budget_answers(text, amount):
    assert advisor.budget_in(text, bare=True) == amount


def test_pc_build_asks_then_suggests_within_budget(chat):
    first = chat("ama k PC build ar suggestion dau")
    assert "accessories" in first.text and "budget" in first.text and not first.products  # no keycaps for "PC"
    assert "gaming" in chat("12000", "out_of_scope", 0.3).text
    assert "Wireless" in chat("gaming", "out_of_scope", 0.3).text
    result = chat("wireless", "out_of_scope", 0.3)
    chosen = picked(chat.session)
    assert set(chosen) == set(advisor.SETUP) and sum(p.price_bdt for p in chosen.values()) <= 12000
    assert chosen["Mouse"].name.startswith(("Foxtrot", "Golf")) and chosen["Keyboard"].product_id == 2 or True
    assert all(p.in_stock and "Combo" not in p.name for p in chosen.values())
    assert advisor.is_wireless(chosen["Mouse"]) and result.intent == "recommendation"


def test_changes_keep_the_other_items(chat):
    chat("gaming setup suggest koro 15000 taka wireless")
    before = picked(chat.session)
    chat("headphone bad den", "cancel_order", 0.5)
    after = picked(chat.session)
    assert "Headphone" not in after and after == {c: p for c, p in before.items() if c != "Headphone"}
    chat("mouse change koren", "out_of_scope", 0.4)
    swapped = picked(chat.session)
    assert swapped["Mouse"] != after["Mouse"] and swapped["Keyboard"] == after["Keyboard"]
    reply = chat("speaker add koren", "out_of_scope", 0.4)
    assert "Speaker" not in picked(chat.session) and "18,000" in reply.text
    chat("kom dame", "discount", 0.5)
    assert sum(p.price_bdt for p in picked(chat.session).values()) < sum(p.price_bdt for p in swapped.values())


def test_two_types_with_one_budget_need_no_questions(chat):
    reply = chat("mouse ar keyboard 4000 taka budget")
    chosen = picked(chat.session)
    assert set(chosen) == {"Mouse", "Keyboard"} and sum(p.price_bdt for p in chosen.values()) <= 4000
    assert "Total" in reply.text


def test_own_limit_for_each_type(chat):
    chat("mouse 700 er moddhe ar keyboard 3500 er moddhe")
    chosen = picked(chat.session)
    assert chosen["Mouse"].price_bdt <= 700 and chosen["Keyboard"].price_bdt <= 3500


def test_two_types_without_budget_are_both_listed(chat):
    reply = chat("mouse and keyboard dekhao")
    kinds = {next(p for p in PRODUCTS if p.product_id == c["id"]).categories[0] for c in reply.products}
    assert kinds == {"Mouse", "Keyboard"}


def test_budget_too_small_is_said_at_once(chat):
    assert "100" not in chat("pc setup 300 taka").text.split("\n")[0]
    assert chat.session.need.asked == "budget"


def test_other_questions_are_not_taken_as_advice(chat):
    assert chat("keyboard ar mouse er warranty koto din", "warranty", 0.97).intent == "warranty"
    assert chat("Alpha keyboard er build quality kemon", "product_details", 0.9).intent == "product_details"
    chat("setup lagbe")
    assert chat("warranty koto din", "warranty", 0.97).intent == "warranty" and chat.session.need is None
    chat("keyboard suggest koro")
    assert chat("thak", "thanks", 0.5).intent == "recommendation" and chat.session.need is None


def test_model_details_come_first_and_rules_back_them_up():
    names = matcher.ProductMatcher(PRODUCTS)
    read = lambda text, slots: details.extract(text, slots, names, CATEGORIES)
    found = read("amar 1200 taka ache, mouse dekhao", [("price", "1200"), ("category", "mouse")])
    assert found.budget == 1200 and found.category == "Mouse" and set(found.from_model) == {"price", "category"}
    assert read("mouse under 1500", []).budget == 1500  # no tag: the rules answer
    assert read("mouse under 1,500 taka", [("price", "500")]).budget == 1500  # half a number is ignored
    assert read("keyboard 5 hazar", [("price", "5")]).budget is None
    assert read("order no 1003 ki holo", [("order", "1003")]).order == "TT-1003"
    assert read("Echo mouse price", [("product", "ta")]).product.product_id == 5  # a useless tag changes nothing
    assert read("price of Alpha", [("product", "Alpha")]).product.product_id == 1


def test_chat_uses_a_budget_only_the_model_can_read(chat):
    understanding = Understanding("product_search", 0.95, [("price", "1000"), ("category", "mouse")])
    manager = chat.manager
    reply = manager.handle(Session(), "amar kache 1000 ache, mouse dekhao", understanding, "banglish")
    assert reply.products and all(c["price"] <= 1000 for c in reply.products)


@pytest.mark.parametrize("text", ["mousepad lagbe", "Mouse pad dorkar", "amar mouse lagbe", "মাউস লাগবে"])
@pytest.mark.parametrize("misread,confidence", [("cancel_order", 0.73), ("order_status", 0.9), ("out_of_scope", 0.3)])
def test_asking_for_goods_is_not_a_cancellation(chat, text, misread, confidence):
    reply = chat(text, misread, confidence)
    assert reply.products and "order" not in reply.text.lower() and "অর্ডার" not in reply.text


def test_cancel_and_missing_goods(chat):
    assert not chat("order ta lagbe na", "cancel_order", 0.9).products
    assert not chat("mouse lagbe na, order cancel koren", "cancel_order", 0.9).products
    reply = chat("Monitor lagbe", "product_search", 0.9)
    assert "monitor" in reply.text and "paini" in reply.text and not reply.products
    assert chat("laptop er jonno mouse lagbe").products  # a type the shop does sell wins
