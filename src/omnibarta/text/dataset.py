"""Assemble the support data, remove bad rows with a reason, and split it safely."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

from omnibarta.catalog import Catalog
from omnibarta.config import REPO_ROOT, Config, hub_cache_dir
from omnibarta.language import clean_text
from omnibarta.text import examples as data

MAX_CHARS = 300
MASSIVE_ROWS = {"train": 600, "validation": 100, "test": 150}
# MASSIVE topics that overlap shop intents and so must not be labelled out_of_scope.
_OVERLAP = ("greet", "email", "general_", "takeaway", "social")


@dataclass
class Dataset:
    labels: list[str]
    train: list[data.Example]
    val: list[data.Example]
    tests: dict[str, list[data.Example]]
    rejected: list[dict]


def key(text: str) -> str:
    return " ".join(text.lower().split()).strip(" .?!।")


def read_probe(path: Path) -> list[data.Example]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [data.Example(r["text"], r["intent"], r["language"], "probe") for r in csv.DictReader(handle, delimiter="\t")]


def massive_examples(cache: Path, split: str, seed: int = 42) -> list[data.Example]:
    """Bangla requests about unrelated topics (alarms, music, weather) as out_of_scope."""
    import pyarrow.parquet as pq

    found = sorted(cache.glob(f"datasets--AmazonScience--massive/snapshots/*/bn-BD/{split}/*.parquet"))
    if not found:
        return []
    table = pq.read_table(found[0], columns=["intent", "utt"])
    names = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["intent"]["names"]
    rows = [text for number, text in zip(table["intent"].to_pylist(), table["utt"].to_pylist())
            if not any(part in names[number] for part in _OVERLAP)]  # fmt: skip
    picked = random.Random(seed).sample(rows, min(MASSIVE_ROWS[split], len(rows)))
    return [data.Example(clean_text(t), "out_of_scope", "bn", "massive") for t in picked]


def prepare(train: list, val: list, tests: dict[str, list]) -> tuple[list, list, dict, list[dict]]:
    """Ordered rules: bad length, label conflict, duplicate, then leakage between the splits."""
    rejected: list[dict] = []

    def drop(example, split: str, reason: str) -> None:
        rejected.append({"split": split, "reason": reason, "source": example.source, "intent": example.intent,
                         "language": example.language, "text": example.text})  # fmt: skip

    meanings: dict[str, set[str]] = {}
    for example in train:
        meanings.setdefault(key(example.text), set()).add(example.intent)

    def clean(rows: list, split: str, forbidden: set[str]) -> list:
        kept, seen = [], set()
        for example in rows:
            k = key(example.text)
            if not k or len(example.text) > MAX_CHARS:
                drop(example, split, "empty_or_too_long")
            elif split == "train" and len(meanings[k]) > 1:
                drop(example, split, "same_text_two_intents")
            elif k in seen:
                drop(example, split, "duplicate")
            elif k in forbidden:
                drop(example, split, "also_in_an_earlier_split")
            else:
                kept.append(example)
                seen.add(k)
        return kept

    train = clean(train, "train", set())
    used = {key(e.text) for e in train}
    val = clean(val, "validation", used)
    used |= {key(e.text) for e in val}
    tests = {name: clean(rows, name, used) for name, rows in tests.items()}
    return train, val, tests, rejected


def load(config: Config, per_template: int = data.PER_TEMPLATE) -> Dataset:
    cache = hub_cache_dir(config)
    intents = data.load_intents()
    products = [p.name for p in Catalog(config.paths.data_root / "catalog" / "catalog.db").all()]
    if not products:
        raise FileNotFoundError("the catalog is empty; run scripts/prepare/get_products.py first")
    templates = data.template_examples(products, per_template, config.seed, intents)
    ecom_folder = data.snapshot(cache / "datasets--nafiullah--bangla-ecom-voice-decisions")
    bitext_folder = data.snapshot(cache / "datasets--bitext--Bitext-customer-support-llm-chatbot-training-dataset")
    ecom = {s: data.ecom_examples(ecom_folder, s, intents) for s in ("train", "validation", "test")}
    bitext = data.bitext_examples(next(bitext_folder.glob("*.csv")), seed=config.seed, intents=intents)
    massive = {s: massive_examples(cache, s, config.seed) for s in MASSIVE_ROWS}
    tests = {"new phrasings (templates)": templates["test"], "public Bangla e-commerce test": ecom["test"],
             "other-topic Bangla requests (MASSIVE)": massive["test"],
             "shop probe (written by the developer)": read_probe(REPO_ROOT / "configs" / "probes" / "assistant_probe.tsv")}  # fmt: skip
    train, val, tests, rejected = prepare(
        templates["train"] + ecom["train"] + bitext + massive["train"],
        templates["val"] + ecom["validation"] + massive["validation"], {k: v for k, v in tests.items() if v},
    )  # fmt: skip
    return Dataset(sorted(intents["intents"]), train, val, tests, rejected)
