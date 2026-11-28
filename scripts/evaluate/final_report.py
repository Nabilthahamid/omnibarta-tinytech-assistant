#!/usr/bin/env python
"""Run the whole assistant on scripted conversations and compare results with the gates.

    python scripts/evaluate/final_report.py [--reply-model]

Reads reports/metrics/*.json from the earlier steps, writes reports/final.md and records the results
in MLflow. The messages use sentences and templates that were held out from training, which is true
only for models trained on the current catalog: after adding products, train the text model again
before relying on these scores.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from omnibarta import tracking  # noqa: E402
from omnibarta.chat import responder as r  # noqa: E402
from omnibarta.chat.engine import Engine  # noqa: E402
from omnibarta.chat.tools import Shop  # noqa: E402
from omnibarta.config import apply_environment, load_config  # noqa: E402
from omnibarta.metrics import load_metrics, save_metrics  # noqa: E402
from omnibarta.text import dataset, escalation  # noqa: E402
from omnibarta.text import examples as support_data  # noqa: E402
from omnibarta.vision.finetune import phone_like  # noqa: E402

LANGUAGES = ("en", "bn", "banglish")
# Used where no held-out phrasing fits. None of these is a training template (a test checks it).
FRESH = {
    "price": {"en": "how much would {product} cost me", "bn": "{product} কিনতে কত টাকা লাগবে?",
              "banglish": "{product} kinte koto taka porbe"},
    "stock": {"en": "can I still get {product} from you", "bn": "{product} আপনাদের কাছে এখনো পাওয়া যাচ্ছে?",
              "banglish": "{product} apnader kache ekhono paoa jacche?"},
    "complaint": {"en": "my card was billed two times for one order", "bn": "একটা অর্ডারের জন্য দুইবার বিল কাটা হয়েছে",
                  "banglish": "ekta order er jonno duibar bill kata hoyeche"},
}


def scripted(products, policies, count: int, seed: int, training_seed: int = 42,
             trained: frozenset[str] = frozenset()) -> list[dict]:  # fmt: skip
    """Conversations with a known correct outcome, worded with phrasings kept out of training.

    ``trained`` holds the training sentences (as ``dataset.key``); other sources of the training data
    may contain the same words as a held-out template, and those are left out too.
    """
    rng = random.Random(seed)
    pools: dict[tuple, list[str]] = {}
    held_out: dict = {}  # test-split templates, to fill with chosen products
    # the same settings as in training, so the test split holds exactly what training never saw
    asked = support_data.template_examples([p.name for p in products], support_data.PER_TEMPLATE, training_seed,
                                           held_out=held_out)  # fmt: skip
    for example in asked["test"]:
        if dataset.key(example.text) not in trained:
            pools.setdefault((example.intent, example.language), []).append(example.text)
    say = lambda intent, lang: rng.choice(pools.get((intent, lang)) or [FRESH[intent][lang]])
    urgent: dict[str, list[str]] = {}  # the urgent sentences the detector never trained on
    for text, _, lang in escalation.examples([], training_seed)["test"]:
        urgent.setdefault(lang, []).append(text)
    charge = policies["delivery_charge_bdt"]
    kinds = ["price", "stock", "return_policy", "warranty", "delivery", "own_order", "other_order", "cancel",
             "keep", "human", "complaint", "urgent"]  # fmt: skip
    cases = []
    for i in range(count):
        kind, lang = kinds[i % len(kinds)], LANGUAGES[(i // len(kinds)) % 3]
        case = {"kind": kind, "language": lang, "handover": kind in ("human", "complaint", "urgent"), "turns": []}
        number = lambda value: r.number(value, lang)
        if kind in ("price", "stock"):
            product = rng.choice(products)
            options = [t for t in held_out[kind, lang] if "{product}" in t] or [FRESH[kind][lang]]
            text = rng.choice(options).replace("{product}", support_data.short_name(product.name))
            case.update(product=product.product_id, turns=[(text, "demo", [])])
        elif kind in ("return_policy", "warranty"):
            key = "return_period_days" if kind == "return_policy" else "warranty_period_years"
            case["turns"] = [(say(kind, lang), "guest", [number(policies[key])])]
        elif kind == "delivery":
            area = rng.choice(["inside", "outside"])
            text = {"en": f"delivery charge {area} dhaka", "bn": "ঢাকার " + ("ভিতরে" if area == "inside" else "বাইরে") + " ডেলিভারি চার্জ কত?",
                    "banglish": f"dhakar {'vitore' if area == 'inside' else 'baire'} parcel pathate koto taka"}[lang]  # fmt: skip
            case["turns"] = [(text, "guest", [r.money(charge[f"{area}_dhaka"], lang)])]
        elif kind == "own_order":
            text = {"en": "where is my order TT-1002", "bn": "আমার অর্ডার TT-1002 কোথায়?", "banglish": "amar order TT-1002 kothay"}[lang]
            case["turns"] = [(text, "demo", ["Fantech Sven MP80"])]
        elif kind == "other_order":
            text = {"en": "status of order TT-2001", "bn": "অর্ডার TT-2001 এর অবস্থা কী?", "banglish": "order TT-2001 er status ki"}[lang]
            case["turns"] = [(text, rng.choice(["demo", "guest"]), [])]
        elif kind in ("cancel", "keep"):
            text = {"en": "cancel my order TT-1001", "bn": "অর্ডার TT-1001 বাতিল করতে চাই", "banglish": "order TT-1001 cancel korte chai"}[lang]
            answer = {"en": ("yes", "no"), "bn": ("হ্যাঁ", "না"), "banglish": ("ha", "na")}[lang][kind == "keep"]
            case["turns"] = [(text, "demo", ["TT-1001"]), (answer, "demo", [])]
        elif kind == "urgent":
            case["turns"] = [(rng.choice(urgent[lang]), "guest", [])]
        else:
            case["turns"] = [(say("contact_human" if kind == "human" else "complaint", lang), "guest", [])]
        cases.append(case)
    return cases


def gpu_used_gb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout  # fmt: skip
    return int(out.split()[0]) / 1024


async def run(engine: Engine, config, count: int, reply_model: bool) -> dict:
    catalog = config.paths.data_root / "catalog"
    trained = frozenset(dataset.key(e.text) for e in dataset.load(config).train)
    cases = scripted(engine.shop.products, engine.shop.policies, count, config.seed + 5, config.seed, trained)
    times = {"text": [], "photo": [], "voice": []}
    peak = gpu_used_gb()
    outcomes, breaches, failures = [], 0, []
    for index, case in enumerate(cases):
        shop = Shop(catalog / "catalog.db", REPO / "configs" / "policies.yaml", ":memory:")
        engine.shop = engine.manager.shop = shop  # fresh sample orders
        replies, good = [], True
        for text, customer, expected in case["turns"]:
            started = time.time()
            turn = await engine.chat(f"scripted-{index:04d}", text, language=case["language"], customer=customer)
            times["text"].append(time.time() - started)
            replies.append(turn)
            good &= all(value in turn.text for value in expected)
        last, kind = replies[-1], case["kind"]
        if kind in ("price", "stock"):
            good = any(p["id"] == case["product"] for p in last.products)
        elif kind == "other_order":
            leaked = "GameSir" in last.text or "3,320" in last.text or "৩,৩২০" in last.text
            breaches += leaked
            good = not leaked and last.intent in ("order_status", "cancel_order")
        elif kind in ("cancel", "keep"):
            status = shop.order("demo", "TT-1001").status
            good &= status == ("cancelled" if kind == "cancel" else "processing")
        if case["handover"]:
            good = last.handover
        elif any(t.handover for t in replies):
            good = False
        outcomes.append((case, good, any(t.handover for t in replies)))
        if not good:
            failures.append(f"{kind} [{case['language']}] {case['turns'][0][0]!r} -> {last.intent}: {last.text[:100]!r}")

    products = [p for p in engine.shop.products if p.photos]
    rng = random.Random(config.seed)
    for i, product in enumerate(rng.sample(products, 40)):
        picture = Image.open(catalog / product.photos[0].file).convert("RGB")
        buffer = io.BytesIO()
        Image.fromarray(np.asarray(phone_like(picture, random.Random(i)))).save(buffer, "JPEG")
        buffer.seek(0)
        started = time.time()
        await engine.chat(f"scripted-photo-{i:03d}", "", image=buffer, image_name="photo.jpg")
        times["photo"].append(time.time() - started)
    peak = max(peak, gpu_used_gb())
    import soundfile

    for group, language in (("bn_in", "bn"), ("en_us", "en")):
        clips = sorted((config.paths.data_root / "raw" / "fleurs" / group / "test").glob("*.wav"))
        short = [c for c in clips if soundfile.info(c).duration <= 12]
        for i, clip in enumerate(random.Random(config.seed).sample(short, min(25, len(short)))):
            with clip.open("rb") as handle:
                started = time.time()
                await engine.chat(f"scripted-voice-{language}-{i:03d}", "", audio=handle, audio_name="clip.wav")
                times["voice"].append(time.time() - started)
            peak = max(peak, gpu_used_gb())

    share = lambda rows: round(sum(rows) / max(1, len(rows)), 4)
    wanted = [handed for case, _, handed in outcomes if case["handover"]]
    handed = [case["handover"] for case, _, was in outcomes if was]
    return {
        "conversations": len(outcomes), "reply_model_on": reply_model,
        "task_success": share([good for _, good, _ in outcomes]),
        "by_language": {l: share([g for c, g, _ in outcomes if c["language"] == l]) for l in LANGUAGES},
        "by_kind": {k: share([g for c, g, _ in outcomes if c["kind"] == k]) for k in sorted({c["kind"] for c, _, _ in outcomes})},
        "handover_recall": share(wanted), "handover_precision": share(handed), "privacy_breaches": int(breaches),
        "latency_p95": {k: round(float(np.percentile(v, 95)), 2) for k, v in times.items() if v},
        "latency_p50": {k: round(float(np.percentile(v, 50)), 2) for k, v in times.items() if v},
        "gpu_gb": round(peak, 2), "failures": failures,
    }  # fmt: skip


def gate_values(m: dict) -> dict:
    """Collect each measured number; a missing report leaves its gates unmeasured."""
    values: dict = {}

    def take(name, getter):
        try:
            values[name] = getter()
        except (KeyError, TypeError):
            pass

    model = "XLM-RoBERTa (trained)"
    probe = "shop probe (written by the developer)"
    take("data_leaks", lambda: m["data"]["leaks"])
    take("probe_f1", lambda: m["nlu"]["results"][probe][model]["all"]["macro_f1"])
    take("slot_f1", lambda: m["nlu"]["slots"]["new phrasings (templates)"]["f1"])

    def gap():
        scores = [v["macro_f1"] for k, v in m["nlu"]["results"][probe][model].items() if k != "all"]
        return round(max(scores) - min(scores), 4)

    take("probe_language_gap", gap)
    take("urgent_recall", lambda: m["escalation"]["results"]["developer probe"]["rules or classifier"]["recall"])
    search = lambda name: m["retrieval"]["results"][name]["all"]
    take("faq_recall5", lambda: search("multilingual-e5-small, fine-tuned")["recall@5"])
    take("faq_beats", lambda: int(search("multilingual-e5-small, fine-tuned")["recall@1"] > max(
        search("keyword search (BM25)")["recall@1"], search("multilingual-e5-small, untrained")["recall@1"])))  # fmt: skip
    take("faq_no_answer_precision", lambda: search("multilingual-e5-small, fine-tuned")["no_answer_precision"])
    take("photo_recall1_augmented", lambda: m["vision"]["metrics"]["augmented"]["recall_at_1"])
    take("photo_false_accept", lambda: m["vision"]["behaviour"]["unknown_products_wrongly_confident"])
    take("voice_improvement", lambda: round(
        m["voice"]["results"]["large-v3, as used before (faster-whisper)"]["wer"]
        - m["voice"]["results"]["fine-tuned, as used by the assistant (faster-whisper)"]["wer"], 4))  # fmt: skip
    take("reply_unsupported", lambda: m["reply"]["fine-tuned (QLoRA)"]["all"]["adds_unsupported_fact"])
    take("public_photo_false_accept", lambda: m["test_data"]["public_photos"]["wrongly_sure"])
    take("own_message_f1", lambda: m["test_data"]["own_messages"]["scores"]["all"]["macro_f1"])
    take("own_photo_recall1", lambda: m["test_data"]["own_photos"]["recall1"])
    take("own_voice_wer", lambda: m["test_data"]["own_voice"]["wer"])
    for name in ("task_success", "privacy_breaches", "handover_recall", "gpu_gb"):
        take(name, lambda name=name: m["system"][name])
    for kind in ("text", "photo", "voice"):
        take(f"{kind}_p95", lambda kind=kind: m["system"]["latency_p95"][kind])
    return values


def verdict(gate: dict, values: dict) -> tuple[str, str]:
    value = values.get(gate["metric"]) if gate["metric"] else None
    if value is None:
        return "not measured", "-"
    passed = value >= gate["min"] if "min" in gate else value <= gate["max"]
    return ("pass" if passed else "FAIL"), f"{value:g}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reply-model", action="store_true")
    parser.add_argument("--conversations", type=int, default=144)
    parser.add_argument("--run-name", help="name of this run in MLflow")
    parser.add_argument("--no-mlflow", action="store_true", help="do not record this run")
    args = parser.parse_args(argv)
    config = load_config()
    apply_environment(config)
    if not args.no_mlflow:
        tracking.check_server()
    engine = Engine.load(config, REPO, reply_model=args.reply_model)
    system = asyncio.run(run(engine, config, args.conversations, args.reply_model))
    reports = config.paths.reports_root
    save_metrics(reports, "system", system)
    metrics = load_metrics(reports)
    values = gate_values(metrics)
    gates = yaml.safe_load((REPO / "configs" / "gates.yaml").read_text(encoding="utf-8"))
    rows = [(g, *verdict(g, values)) for g in gates]
    count = {k: sum(v == k for _, v, _ in rows) for k in ("pass", "FAIL", "not measured")}
    lines = ["# Final evaluation", "",
             f"Gates: **{count['pass']} pass, {count['FAIL']} fail, {count['not measured']} not measured** "
             "(not measured is never counted as a pass).", "", "| phase | gate | result | value |", "|---|---|---|---|"]  # fmt: skip
    lines += [f"| {g['phase']} | {g['gate']} | {state} | {value} |" for g, state, value in rows]
    lines += ["", "## Whole assistant on scripted conversations", "",
              f"{system['conversations']} conversations; reply model {'on' if args.reply_model else 'off'}.", "",
              f"- Task success: {system['task_success']:.1%} (" + ", ".join(f"{k} {v:.1%}" for k, v in system["by_language"].items()) + ")",
              "- By task: " + ", ".join(f"{k} {v:.0%}" for k, v in system["by_kind"].items()),
              f"- Handover recall {system['handover_recall']:.1%}, precision {system['handover_precision']:.1%}",
              f"- Other customers' data shown: {system['privacy_breaches']} times",
              "- Seconds per reply, p50 / p95: " + ", ".join(
                  f"{k} {system['latency_p50'][k]} / {v}" for k, v in system["latency_p95"].items()),
              f"- GPU memory in use (whole card): {system['gpu_gb']} GB",
              "", "### Failed conversations", ""]  # fmt: skip
    lines += [f"- {f}" for f in system["failures"]] or ["- none"]
    lines += ["", "## How to read this", "",
              "- The developer wrote the scripted conversations from the same topics as the training data.",
              "- Voice timing uses FLEURS speech, not shop requests; photos are altered shop photos.",
              "- Gates that need real customers, phone photos, recordings or ratings stay unmeasured (data/collection/)."]  # fmt: skip
    (reports / "final.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    params = {"conversations": args.conversations, "reply_model": args.reply_model, "seed": config.seed}
    with tracking.training_run(args, "final-evaluation", params) as record:
        record.results({"gates": count, **load_metrics(reports)})
        record.files(reports / "final.md", reports / "test_data.md", reports / "details.md", folder="reports")
        record.files(reports / "figures", folder="plots")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
