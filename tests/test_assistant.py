"""The conversation, tools, matching, web server and model code, without trained models."""

import io
import threading

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.server import create_app
from omnibarta.catalog import Catalog, Photo, Product, Variation
from omnibarta.chat import matcher
from omnibarta.chat.engine import Engine
from omnibarta.chat.manager import DialogueManager, Session
from omnibarta.chat.tools import Shop
from omnibarta.text import escalation
from omnibarta.text import examples as support_data
from omnibarta.text.model import IGNORE, TAGS, JointNLU, Understanding, align_tags, decode_spans
from omnibarta.vision.finetune import Photos, calibrate, choose_held_out, evaluate, supcon_loss, train_head
from omnibarta.vision.search import ImageIndex, ImageResult, Thresholds
from tests.conftest import load_script

POLICIES = """return_period_days: 2
warranty_period_years: 1
delivery_charge_bdt: {inside_dhaka: 70, outside_dhaka: 130}
delivery_time_days: 2
contact: {hotline: "01581-803013"}
"""


def product(pid, name, price, category, brand="", **extra):
    return Product(product_id=pid, name=name, url=f"https://shop.test/{pid}", price_bdt=price,
                   regular_price_bdt=price, in_stock=extra.pop("in_stock", True), categories=[category],
                   brands=[brand] if brand else [], **extra)  # fmt: skip


PRODUCTS = [
    product(1, "EWEADN E7", 1250, "Mouse", "EWEADN", variations=[
        Variation(variation_id=11, attributes={"Colour": "Black"}, price_bdt=1250, in_stock=True),
        Variation(variation_id=12, attributes={"Colour": "White"}, price_bdt=1250, in_stock=False)],
        photos=[Photo(file="photos/1/a.png", url="u", sha256="x", width=10, height=10)]),
    product(2, "Fantech Sven MP80 Gaming Black Mouse Pad", 550, "Mouse Pad", "FANTECH"),
    product(3, "VXE R1 SE+ Wireless Gaming Mouse", 2599, "Mouse", "VXE"),
    product(4, "VXE R1 Pro Dual Mode Wireless Gaming Mouse", 4499, "Mouse", "VXE", in_stock=False),
    product(5, "AULA F75 Pro Wireless Mechanical Keyboard", 5099, "Keyboard", "Aula"),
]  # fmt: skip


@pytest.fixture
def shop(tmp_path):
    catalog = Catalog(tmp_path / "catalog.db")
    catalog.save(PRODUCTS)
    catalog.close()
    (tmp_path / "policies.yaml").write_text(POLICIES, encoding="utf-8")
    return Shop(tmp_path / "catalog.db", tmp_path / "policies.yaml")


@pytest.fixture
def bot(shop):
    manager = DialogueManager(shop, support_data.load_intents()["categories"])
    session = Session()

    def say(text, intent="out_of_scope", confidence=0.99, language="en", image=None):
        understanding = Understanding(intent, confidence) if text else None
        return manager.handle(session, text, understanding, language, image)

    say.session, say.manager = session, manager
    return say


@pytest.mark.parametrize("text,expected", [
    ("mouse under 1500", 1500), ("2000 takar moddhe keyboard", 2000), ("২০০০ টাকার মধ্যে মাউস", 2000),
    ("budget 3k", 3000), ("gamepad below ৳2,500", 2500), ("EWEADN E7 price", None)])  # fmt: skip
def test_price_limit(text, expected):
    assert matcher.price_limit(text) == expected


def test_entities():
    categories = support_data.load_intents()["categories"]
    assert matcher.category("ekta mouse pad lagbe", categories) == "Mouse Pad"
    assert matcher.category("গেমিং মাউস দেখান", categories) == "Mouse"
    assert matcher.category("keyboards please", categories) == "Keyboard"
    assert matcher.category("hello", categories) is None
    assert matcher.order_id("track TT-1001") == matcher.order_id("অর্ডার ১০০১ কোথায়") == "TT-1001"
    assert matcher.order_id("mouse under 1500") is None
    assert matcher.delivery_area("dhakar baire charge koto") == "outside"
    assert matcher.delivery_area("ঢাকায় ডেলিভারি") == "inside"
    assert matcher.delivery_area("delivery charge") is None
    assert matcher.colour("কালো টা আছে?") == "black"


def test_product_matching(shop):
    find = matcher.ProductMatcher(shop.products)
    assert find.resolve("eweadn e7 er dam koto")[0].product_id == 1
    assert find.resolve("fantech mp 80 price")[0].product_id == 2
    chosen, choices = find.resolve("vxe r1 mouse")
    assert chosen is None and {p.product_id for p in choices} == {3, 4}
    assert find.resolve("gaming mouse under 1500") == (None, [])


def test_price_stock_and_followups(bot):
    reply = bot("EWEADN E7 er dam koto", "price", language="banglish")
    assert "৳1,250" in reply.text and reply.products[0]["id"] == 1
    reply = bot("white color ta ache?", "stock", language="banglish")
    assert "White color ta nei" in reply.text and "Black" in reply.text  # remembers the product
    reply = bot("দাম কত?", "price", language="bn")
    assert "৳১,২৫০" in reply.text


def test_ambiguous_names_offer_choices(bot):
    reply = bot("price of vxe r1", "price")
    assert len(reply.products) == 2 and "1." in reply.text
    reply = bot("2")
    assert reply.intent == "price" and "costs" in reply.text


def test_search_by_type_and_budget(bot):
    reply = bot("mouse under 3000", "product_search")
    assert [p["id"] for p in reply.products] == [3, 1]
    assert "found nothing" in bot("keyboard under 100", "product_search").text


@pytest.mark.parametrize("language,expected", [("en", "2 days"), ("bn", "২ দিনের"), ("banglish", "2 diner")])
def test_return_rule(bot, language, expected):
    assert expected in bot("return?", "return_policy", language=language).text


def test_shop_rules(bot):
    assert "1 year" in bot("warranty?", "warranty").text
    assert "৳130" in bot("dhakar baire delivery charge", "delivery").text
    assert "৳70" in bot("inside dhaka charge", "delivery").text and "৳130" not in bot("inside dhaka", "delivery").text
    both = bot("delivery charge?", "delivery").text
    assert "৳70" in both and "৳130" in both


def test_cancel_needs_confirmation(bot, shop):
    assert "order number" in bot("cancel my order", "cancel_order").text
    assert "yes or no" in bot("TT-1001", "out_of_scope", 0.2).text
    assert shop.order("demo", "TT-1001").status == "processing"
    assert "yes or no" in bot("hmm", "out_of_scope", 0.3).text
    assert "cancelled" in bot("yes").text and shop.order("demo", "TT-1001").status == "cancelled"


def test_cancel_can_be_refused_and_shipped_orders_stay(bot, shop):
    bot("cancel TT-1001", "cancel_order")
    assert "not cancelled" in bot("না", language="en").text
    assert "cannot be cancelled" in bot("cancel TT-1002", "cancel_order").text
    assert shop.order("demo", "TT-1001").status == "processing"


def test_other_customers_orders_are_hidden(bot, shop):
    assert "could not find" in bot("status of TT-2001", "order_status").text
    assert "could not find" in bot("cancel TT-2001", "cancel_order").text
    assert shop.order("someone-else", "TT-2001").status == "processing"


def test_handover(bot, shop):
    reply = bot("I want a human", "contact_human")
    assert reply.handover and "HELP-0001" in reply.text and "01581-803013" in reply.text
    assert not bot("blah", "price", 0.1).handover
    assert bot("blah blah", "price", 0.1).handover  # not understood twice


def test_photo_decisions(bot):
    reply = bot("", image=ImageResult("match", [(1, 0.95)]))
    assert "EWEADN E7" in reply.text and "৳1,250" in reply.text
    reply = bot("eta koto?", "price", image=ImageResult("ambiguous", [(3, 0.8), (4, 0.79)]), language="banglish")
    assert len(reply.products) == 2
    assert "৳4,499" in bot("2", language="banglish").text
    assert "could not find" in bot("", image=ImageResult("not_found", [])).text


def test_slot_tags_round_trip():
    text = "price of EWEADN E7 please"
    offsets = [(0, 0), (0, 5), (6, 8), (9, 15), (16, 18), (19, 25), (0, 0)]
    tags = align_tags(offsets, [(9, 18, "product")])
    assert tags[0] == IGNORE and TAGS[tags[3]] == "B-product" and TAGS[tags[4]] == "I-product" and tags[5] == 0
    assert decode_spans(text, offsets, [t if t >= 0 else 0 for t in tags]) == [("product", "EWEADN E7")]
    assert set(align_tags(offsets, None)) == {IGNORE}


def test_template_data_spans_are_exact_and_split_by_template():
    splits = support_data.template_examples(["EWEADN E7", "AULA F75 Pro Keyboard"], per_template=3)
    for rows in splits.values():
        for row in rows:
            for start, end, kind in row.spans:
                assert 0 <= start < end <= len(row.text)
                if kind == "product":
                    assert row.text[start:end].lower().startswith(("eweadn", "aula"))
    assert {e.intent for e in splits["train"]} == set(support_data.load_intents()["intents"])
    train = {e.text for e in splits["train"]}
    assert not train & {e.text for e in splits["test"] if len(e.text) > 25}
    assert support_data.short_name("VXE R1 SE+ Wireless Gaming Mouse") == "VXE R1 SE+"


def test_joint_model_shapes_and_loss():
    from transformers import XLMRobertaConfig, XLMRobertaModel

    encoder = XLMRobertaModel(XLMRobertaConfig(vocab_size=100, hidden_size=32, num_hidden_layers=1,
                                               num_attention_heads=4, intermediate_size=64), add_pooling_layer=False)  # fmt: skip
    model = JointNLU(encoder, intents=5)
    ids = torch.randint(3, 90, (2, 7))
    out = model(ids, torch.ones_like(ids), torch.tensor([1, 2]), torch.zeros_like(ids))
    assert out["intent_logits"].shape == (2, 5) and out["tag_logits"].shape == (2, 7, len(TAGS))
    assert torch.isfinite(out["loss"])
    unlabelled = model(ids, torch.ones_like(ids), torch.tensor([1, 2]), torch.full_like(ids, IGNORE))
    assert torch.isfinite(unlabelled["loss"])


def test_image_index_decisions():
    vectors = torch.eye(4)
    index = ImageIndex(vectors, [10, 10, 20, 30], Thresholds(match_score=0.9, margin=0.1, floor=0.5))
    assert index.decide(index.rank(torch.tensor([1.0, 0, 0, 0]))).decision == "match"
    close = torch.nn.functional.normalize(torch.tensor([0.0, 0, 1, 1]), dim=0)
    assert index.decide(index.rank(close)).decision == "ambiguous"
    assert index.decide(index.rank(torch.tensor([-1.0, 0, 0, 0]))).decision == "not_found"
    assert [p for p, _ in index.rank(vectors[0], exclude_rows=np.array([0, 1]))][0] != 10


def test_contrastive_loss_and_head_training():
    same = torch.tensor([[1.0, 0], [1.0, 0], [0, 1.0], [0, 1.0]])
    labels = torch.tensor([0, 0, 1, 1])
    assert supcon_loss(same, labels) < supcon_loss(same, torch.tensor([0, 1, 0, 1]))
    generator = torch.Generator().manual_seed(0)
    ids = np.repeat(np.arange(12), 3)
    centres = torch.randn(12, 16, generator=generator)
    originals = torch.nn.functional.normalize(centres[ids] + 0.3 * torch.randn(36, 16, generator=generator), dim=1)
    views = torch.nn.functional.normalize(originals[:, None] + 0.1 * torch.randn(36, 3, 16, generator=generator), dim=2)
    held = choose_held_out(ids.tolist())
    assert held.sum() == 12
    photos = Photos(originals, views, ids, held)
    head = train_head(photos, steps=30, products_per_batch=6)
    result = evaluate(photos, views[:, 0], head)
    assert result["metrics"]["held_out"]["queries"] == 12 and result["gallery_photos"] == 24
    thresholds, summary = calibrate(result["scores"])
    assert summary["unknown_products_wrongly_confident"] <= 0.10 + 1e-9
    assert thresholds.floor <= 1.01


class FixedNLU:
    def __call__(self, text):
        return Understanding("price" if "price" in text.lower() else "greet", 0.99)


def png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 0, 0)).save(buffer, "PNG")
    return buffer.getvalue()


def test_web_server(config, shop, tmp_path):
    photos = config.paths.data_root / "catalog" / "photos" / "1"
    photos.mkdir(parents=True)
    (photos / "a.png").write_bytes(png_bytes())
    engine = Engine(config, shop, FixedNLU(), image_search=lambda image: ImageResult("match", [(1, 0.99)]))
    client = TestClient(create_app(engine))
    session = {"session_id": "test-session-1"}
    assert "TinyTech" in client.get("/").text
    assert client.get("/api/health").json()["photo_search"] is True
    reply = client.post("/api/chat", data=session | {"text": "EWEADN E7 price"}).json()
    assert "৳1,250" in reply["text"] and reply["language"] == "en"
    reply = client.post("/api/chat", data=session, files={"image": ("p.png", png_bytes(), "image/png")}).json()
    assert "EWEADN E7" in reply["text"]
    bad = client.post("/api/chat", data=session, files={"image": ("p.png", b"not an image", "image/png")})
    assert bad.status_code == 400 and bad.json()["code"] == "unsupported_type"
    voice = client.post("/api/chat", data=session, files={"audio": ("v.wav", b"RIFF0000WAVE", "audio/wav")})
    assert voice.status_code == 503  # no speech model in this test
    assert client.post("/api/chat", data=session).status_code == 422
    assert client.post("/api/chat", data={"session_id": "x", "text": "hi"}).status_code == 422
    assert client.post("/api/chat", data=session | {"text": "hi"}, headers={"origin": "https://evil.test"}).status_code == 403
    assert client.get("/", headers={"host": "evil.test"}).status_code == 400
    assert client.get("/photos/photos/1/a.png").status_code == 200
    for path in ("/photos/catalog.db", "/photos/../catalog.db", "/photos/photos/1/%2e%2e/%2e%2e/policies.yaml"):
        assert client.get(path).status_code == 404
    assert client.post("/api/reset", data=session).json() == {"ok": True}


def test_orders_survive_sign_ups_and_tickets_at_the_same_moment(shop):
    errors = []

    def work(number):
        try:
            for turn in range(15):
                shop.add_sample_orders(f"user-{number}-{turn}")
                shop.ticket(f"user-{number}", "test", "x")
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert all(len(shop.order_ids(f"user-{n}-{t}")) == 2 for n in range(8) for t in range(15))


def test_scripted_conversations_use_nothing_the_models_trained_on():
    names = [p.name for p in PRODUCTS]
    policies = {"return_period_days": 2, "warranty_period_years": 1,
                "delivery_charge_bdt": {"inside_dhaka": 70, "outside_dhaka": 130}}
    report = load_script("final_report")
    cases = report.scripted(PRODUCTS, policies, 144, 47, 42)
    templates = support_data.load_intents()["intents"]
    for kind, by_language in report.FRESH.items():
        for language, sentence in by_language.items():
            assert sentence not in templates[kind][language]
    trained = support_data.template_examples(names, support_data.PER_TEMPLATE, 42)["train"]
    seen = {e.text for e in trained} | {t for t, urgent, _ in escalation.examples([], 42)["train"] if urgent}
    asked = [c["turns"][0][0] for c in cases if c["kind"] in ("return_policy", "warranty", "human", "complaint", "urgent")]
    assert len(asked) == 60
    assert not [t for t in asked if t in seen]
