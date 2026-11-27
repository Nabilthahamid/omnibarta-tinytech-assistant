#!/usr/bin/env python
"""Score the assistant on test data it never trained on.

    python scripts/evaluate/public_tests.py

Two kinds, always reported separately:
1. public data (scripts/prepare/download.py --test-data), which is not from TinyTech customers;
2. your own sheets in data/collection/, if you have filled them.
Writes reports/test_data.md.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from omnibarta.config import apply_environment, hub_cache_dir, load_config  # noqa: E402
from omnibarta.catalog import Catalog  # noqa: E402
from omnibarta.text.examples import Example, load_intents  # noqa: E402
from omnibarta.metrics import error_rates  # noqa: E402
from omnibarta.metrics import save_metrics  # noqa: E402
from omnibarta.media import load_image  # noqa: E402
from omnibarta.text import dataset, train as trainer  # noqa: E402
from omnibarta.text.model import NLU  # noqa: E402
from omnibarta.vision.search import ImageEncoder  # noqa: E402
from omnibarta.vision.search import ImageSearch  # noqa: E402


def sheet(path: Path, required: tuple[str, ...]) -> list[dict]:
    """Rows of a CSV or TSV file in which every required column is filled."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t" if path.suffix == ".tsv" else ","))
    return [r for r in rows if all((r.get(c) or "").strip() for c in required)]


def consented(rows: list[dict]) -> list[dict]:
    return [r for r in rows if (r.get("consent_yes_no") or "").strip().lower() in ("yes", "y")]


def product_id(value: str, products) -> int | None | str:
    """A catalog id from an id, name or link; ``None`` for 'unknown'; 'bad' if nothing matches."""
    value = value.strip()
    if value.lower() == "unknown":
        return None
    for p in products:
        if value == str(p.product_id) or value.lower() == p.name.lower() or value.rstrip("/") == p.url.rstrip("/"):
            return p.product_id
    return "bad"


def main() -> int:
    config = load_config()
    apply_environment(config)
    cache = hub_cache_dir(config)
    data_root = config.paths.data_root
    nlu = NLU(REPO / "models" / "nlu", cache_dir=cache)
    search = ImageSearch(REPO / "models" / "vision", ImageEncoder(cache_dir=cache))
    metrics: dict = {}
    lines = ["# Results on test data never used for training", "", "## Public data (not TinyTech customers)", ""]

    def intents_table(rows: list[dict]) -> dict:
        examples = [Example(r["text"], r["intent"].strip(), (r.get("language") or "en").strip().lower(), "test") for r in rows]
        guessed = [nlu(e.text).intent for e in examples]
        scores = trainer.evaluate(examples, guessed)
        per = Counter(e.intent for e in examples)
        right = Counter(e.intent for e, g in zip(examples, guessed) if e.intent == g)
        return {"scores": scores, "per_intent": {k: [right[k], per[k]] for k in sorted(per)}}

    for name, rows in dataset.load(config).tests.items():  # test splits never used for training
        if "public" not in name and "MASSIVE" not in name:
            continue
        guessed = [nlu(e.text).intent for e in rows]
        scores = trainer.evaluate(rows, guessed)
        metrics[name] = scores
        lines += [f"### Messages: {name} (n = {len(rows)})", "", "| language | n | accuracy | macro-F1 |", "|---|---|---|---|",
                  *[f"| {k} | {v['n']} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} |" for k, v in scores.items()], ""]  # fmt: skip

    public = sheet(data_root / "test_public" / "messages.tsv", ("text", "intent"))
    if public:
        result = metrics["public_messages"] = intents_table(public)
        lines += [f"### Messages (CLINC150, English, n = {len(public)})", "",
                  f"Accuracy {result['scores']['all']['accuracy']:.3f}, macro-F1 {result['scores']['all']['macro_f1']:.3f}.", "",
                  "| true intent | correct | of |", "|---|---|---|"]  # fmt: skip
        lines += [f"| {k} | {a} | {b} |" for k, (a, b) in result["per_intent"].items()]
        lines.append("")

    photos = sheet(data_root / "test_public" / "not_in_shop.csv", ("file", "group"))
    if photos:
        decisions: dict[str, Counter] = {}
        for row in photos:
            found = search(load_image(data_root / "test_public" / "not_in_shop" / row["file"]))
            decisions.setdefault(row["group"], Counter())[found.decision] += 1
        total = sum((c for c in decisions.values()), Counter())
        lines += [f"### Photos of products the shop does not sell (Amazon Berkeley Objects, n = {len(photos)})", "",
                  "| group | photos | wrongly sure (bad) | asked 'is it one of these?' | said not found (best) |", "|---|---|---|---|---|"]  # fmt: skip
        for name, c in [*sorted(decisions.items()), ("all", total)]:
            n = sum(c.values())
            lines.append(f"| {name} | {n} | {c['match'] / n:.1%} | {c['ambiguous'] / n:.1%} | {c['not_found'] / n:.1%} |")
        metrics["public_photos"] = {"n": len(photos), "wrongly_sure": round(total["match"] / len(photos), 4),
                                    "not_found": round(total["not_found"] / len(photos), 4)}  # fmt: skip
        lines.append("")

    lines += ["## Your own collected data", ""]
    own = data_root / "collection"
    known = set(load_intents()["intents"])
    messages = [r for r in consented(sheet(own / "messages.csv", ("text", "intent"))) if r["intent"].strip() in known]
    if messages:
        result = metrics["own_messages"] = intents_table(messages)
        lines += [f"- Messages: {len(messages)} rows, accuracy {result['scores']['all']['accuracy']:.3f}, "
                  f"macro-F1 {result['scores']['all']['macro_f1']:.3f}"]  # fmt: skip
    products = Catalog(data_root / "catalog" / "catalog.db").all()
    hits, shop_photos, accepted, others, skipped = 0, 0, 0, 0, 0
    for row in consented(sheet(own / "product_photos.csv", ("file_name", "product_id_or_unknown"))):
        path, wanted = own / "photos" / Path(row["file_name"]).name, product_id(row["product_id_or_unknown"], products)
        if not path.is_file() or wanted == "bad":
            skipped += 1
            continue
        found = search(load_image(path))
        if wanted is None:
            others, accepted = others + 1, accepted + (found.decision == "match")
        else:
            shop_photos += 1
            hits += bool(found.candidates) and found.candidates[0][0] == wanted
    if shop_photos or others:
        metrics["own_photos"] = {"shop": shop_photos, "recall1": round(hits / shop_photos, 4) if shop_photos else None,
                                 "unknown": others, "wrongly_sure": round(accepted / others, 4) if others else None}  # fmt: skip
        lines.append(f"- Photos: {metrics['own_photos']}; skipped rows (missing file or unknown product): {skipped}")
    voice = [r for r in consented(sheet(own / "voice_queries.csv", ("file_name", "what_was_said")))
             if (own / "voice" / Path(r["file_name"]).name).is_file()]  # fmt: skip
    if voice:
        from omnibarta.voice.asr import FasterWhisperASR
        from omnibarta.voice.finetune_asr import load_audio

        recogniser = FasterWhisperASR(config.asr, download_root=cache)
        heard = [recogniser.transcribe(load_audio(own / "voice" / Path(r["file_name"]).name)).text for r in voice]
        rates = metrics["own_voice"] = error_rates(heard, [r["what_was_said"] for r in voice], "mixed")
        lines.append(f"- Voice: {rates['n']} recordings (WAV or FLAC), word error rate {rates['wer']:.3f}")
    if not any(k.startswith("own_") for k in metrics):
        lines.append("Nothing yet: fill the sheets with consent marked 'yes', then run this script again.")
    lines += ["", "## How to read this", "",
              "- CLINC150 messages are about banking and general assistants, so only four intents can be compared.",
              "- Amazon catalog photos are clean studio images, not customers' phone photos.",
              "- Neither public set measures Bangla or Banglish."]  # fmt: skip
    config.paths.reports_root.mkdir(parents=True, exist_ok=True)
    (config.paths.reports_root / "test_data.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_metrics(config.paths.reports_root, "test_data", metrics)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
