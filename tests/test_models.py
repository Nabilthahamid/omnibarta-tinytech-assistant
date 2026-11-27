"""Data cleaning, comparisons, answer search, urgency, speech, reply checks and sign-in."""

import numpy as np
import torch
from fastapi.testclient import TestClient

from omnibarta.text.examples import Example
from omnibarta.chat.manager import DialogueManager, Session
from omnibarta.chat import llm, reply_data
from omnibarta.text import dataset, escalation
from omnibarta.text.model import BiLSTMEncoder
from omnibarta.text.model import Understanding
from omnibarta.text.model import JointNLU
from omnibarta.text import faq
from omnibarta.web.app import create_app
from omnibarta.web.auth import Accounts, RateLimit
from omnibarta.chat.engine import Engine
from omnibarta.voice import finetune_asr
from omnibarta.voice.catalog_words import CatalogWords
from tests.test_assistant import PRODUCTS, shop  # noqa: F401  (shop is a fixture)


def row(text, intent="price"):
    return Example(text, intent, "en", "template")


def test_prepare_removes_conflicts_duplicates_and_leaks():
    train, val, tests, rejected = dataset.prepare(
        [row("how much"), row("How much?"), row("hello", "greet"), row("hello", "thanks"), row("keep me")],
        [row("keep me"), row("new one")], {"t": [row("new one"), row("unseen")]})  # fmt: skip
    assert [e.text for e in train] == ["how much", "keep me"]
    assert [e.text for e in val] == ["new one"] and [e.text for e in tests["t"]] == ["unseen"]
    assert {r["reason"] for r in rejected} == {"duplicate", "same_text_two_intents", "also_in_an_earlier_split"}


def test_bilstm_fits_the_joint_model():
    model = JointNLU(BiLSTMEncoder(50, embedding=8, hidden=8, layers=2), intents=3)
    ids = torch.randint(1, 50, (2, 6))
    mask = torch.tensor([[1] * 6, [1] * 3 + [0] * 3])
    out = model(ids, mask, intent=torch.tensor([0, 2]), tags=torch.zeros(2, 6, dtype=torch.long))
    assert out["intent_logits"].shape == (2, 3) and out["tag_logits"].shape[:2] == (2, 6)
    assert torch.isfinite(out["loss"])


def test_retrieval_loss_and_keyword_scores():
    passages = torch.eye(3)
    good = faq.retrieval_loss(passages[:2], passages, torch.tensor([0, 1]))
    bad = faq.retrieval_loss(passages[:2], passages, torch.tensor([2, 2]))
    assert good < 0.01 < bad
    unknown = faq.retrieval_loss(passages[:2], passages, torch.tensor([0, 1]), unknown=passages[:1], margin=0.5)
    assert unknown > good
    scores = faq.bm25_scores("warranty period", ["one year warranty", "delivery charge"])
    assert scores[0] > scores[1] == 0


def test_faq_file_fills_shop_rules_and_splits_without_leaks():
    policies = {"return_period_days": 2, "warranty_period_years": 1, "delivery_time_days": 2,
                "delivery_charge_bdt": {"inside_dhaka": 70, "outside_dhaka": 130},
                "contact": {"hotline": "h", "email": "e", "whatsapp": "w", "facebook": "f"}}  # fmt: skip
    passages, questions = faq.load_faq("configs/faq.yaml", policies)
    answers = {p.key: p.answers["en"] for p in passages}
    assert "2 days" in answers["return_window"] and "৳130" in answers["delivery_outside"]
    parts = faq.split_questions(questions)
    texts = [{q.text for q in parts[name]} for name in ("train", "val", "test")]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2])


def test_urgent_rules():
    assert escalation.rules("my adapter is giving smoke") == "safety"
    assert escalation.rules("আমার টাকা কেটে নিয়েছে") == "money"
    assert escalation.rules("ekdom faltu service") == "angry"
    assert escalation.rules("keyboard er dam koto") is None


def test_urgent_message_reaches_a_person_and_faq_fills_gaps(shop):  # noqa: F811
    class Answers:
        def answer(self, text, language):
            return "Our email address is a@b.c." if "mail" in text else None

    manager = DialogueManager(shop, {}, faq=Answers(), escalation=lambda text: escalation.rules(text))
    session = Session()
    reply = manager.handle(session, "the charger caught fire", Understanding("price", 0.99), "en")
    assert reply.handover and "unplug" in reply.text
    reply = manager.handle(session, "adapter is smoking, smoke!", Understanding("complaint", 0.99), "en")
    assert reply.handover and "unplug" in reply.text  # safety advice even when already seen as a complaint
    noisy = DialogueManager(shop, {}, faq=Answers(), escalation=lambda text: "classifier")
    assert not noisy.handle(Session(), "which mail", Understanding("product_search", 0.3), "en").handover
    reply = manager.handle(session, "which mail", Understanding("out_of_scope", 0.99), "en")
    assert reply.intent == "faq" and "a@b.c" in reply.text


def test_guest_cannot_see_orders(shop):  # noqa: F811
    manager = DialogueManager(shop, {})
    reply = manager.handle(Session(customer="guest"), "TT-1001", Understanding("order_status", 0.99), "en")
    assert "sign in" in reply.text and "EWEADN" not in reply.text


def test_spoken_words_are_repaired():
    words = CatalogWords(["Fantech", "keyboard"])
    text, changes = words.correct("price of the Phantek keybord please")
    assert text == "price of the Fantech keyboard please" and len(changes) == 2
    assert words.correct("what is your return policy")[1] == []
    assert words.correct("ডেলিবারি চার্জ কতো")[0].startswith("ডেলিভারি")


def test_speech_data_split_and_collate():
    clips = [finetune_asr.Clip(None, f"s{i % 10}", "x") for i in range(100)]
    train, val = finetune_asr.split_by_speaker(clips, 20)
    assert not {c.speaker for c in train} & {c.speaker for c in val} and len(val) >= 20
    rows = [{"features": np.zeros((80, 3000), np.float32), "labels": [9, 1, 2]},
            {"features": np.zeros((80, 3000), np.float32), "labels": [9, 3]}]  # fmt: skip
    batch = finetune_asr.Collate(start_token=9)(rows)
    assert batch["input_features"].shape == (2, 80, 3000)
    assert batch["labels"].tolist() == [[1, 2], [3, -100]]


def test_fact_check():
    facts = "EWEADN E7 costs ৳1,250. It is in stock."
    check = lambda reply, **extra: llm.fact_errors(reply, facts, "en", ("Razer",), "EWEADN E7", **extra)
    assert check("Sure! EWEADN E7 is ৳1250 and it is in stock.") == []
    assert any("added number" in e for e in check("EWEADN E7 is ৳1,250, in stock, 2 year warranty."))
    assert any("lost number" in e for e in check("EWEADN E7 is in stock."))
    assert any("changed meaning" in e for e in check("EWEADN E7 is ৳1,250 but currently out of stock."))
    assert any("added brand" in e for e in check("EWEADN E7 ৳1,250, in stock, like Razer."))
    assert "lost product name" in check("It is ৳1,250 and in stock, 7 E.")
    assert "wrong script" in llm.fact_errors("EWEADN E7 costs ৳1,250. It is in stock.", facts, "bn", name="EWEADN E7")


def test_reply_targets_pass_the_fact_check():
    for example in reply_data.build(PRODUCTS, [], 120, seed=1):
        assert llm.fact_errors(example.target, example.facts, example.language, name=example.name) == [], example


def test_sign_in_and_limits(config, shop):  # noqa: F811
    now = [0.0]
    limit = RateLimit(2, 60, clock=lambda: now[0])
    assert limit.allow("a") and limit.allow("a") and not limit.allow("a") and limit.allow("b")
    now[0] = 61
    assert limit.allow("a")

    class Orders:
        def __call__(self, text):
            return Understanding("order_status", 0.99)

    accounts = Accounts()
    client = TestClient(create_app(Engine(config, shop, Orders()), accounts, per_minute=4))
    ask = {"session_id": "test-session-2", "text": "TT-3001"}
    assert "sign in" in client.post("/api/chat", data=ask).json()["text"].lower()
    mine = {"email": "A@Example.com", "password": "long enough"}
    assert client.post("/api/register", data=mine | {"password": "short"}).status_code == 400
    assert client.post("/api/register", data=mine | {"email": "nonsense"}).status_code == 400
    first = client.post("/api/register", data=mine).json()
    assert first["orders"] == ["TT-3001", "TT-3002"]
    assert client.post("/api/register", data=mine).status_code == 400  # the email is taken
    stored = accounts.db.execute("SELECT email, password FROM users").fetchall()
    assert stored[0][0] == "a@example.com" and b"long enough" not in stored[0][1]
    assert client.post("/api/login", data=mine | {"password": "wrong password"}).status_code == 401
    assert client.post("/api/login", data=mine | {"email": "b@example.com"}).status_code == 401
    token = client.post("/api/login", data=mine).json()["token"]
    assert "EWEADN" in client.post("/api/chat", data=ask | {"token": token}).json()["text"]
    other = client.post("/api/register", data=mine | {"email": "b@example.com"}).json()
    assert other["orders"] == ["TT-3003", "TT-3004"]
    peek = client.post("/api/chat", data=ask | {"token": other["token"]}).json()["text"]
    assert "EWEADN" not in peek  # another customer's order stays hidden
    client.post("/api/logout", data={"token": token})
    assert "EWEADN" not in client.post("/api/chat", data=ask | {"token": token}).json()["text"]
    assert client.post("/api/chat", data=ask).status_code == 429
    assert client.get("/healthz").status_code == 200
