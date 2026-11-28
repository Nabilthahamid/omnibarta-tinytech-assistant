"""Training data for the understanding model.

Three sources: sentences filled from this project's templates (with exact detail spans),
the public Bangla e-commerce set, and mapped English rows from Bitext. Template sentences
are split by template, so test sentences use phrasings never seen in training.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from omnibarta.config import REPO_ROOT
from omnibarta.language import clean_text

INTENTS_FILE = REPO_ROOT / "configs" / "intents.yaml"
SLOT_TYPES = ("product", "category", "order", "price")
PER_TEMPLATE = 14  # sentences made from each template with a placeholder, for training
_GENERIC = set(
    """gaming wireless wired mechanical keyboard mouse gamepad controller headphone headset keycap keycaps switch
    switches mousepad pad tri-mode dual-mode tri dual mode rgb pro-grade pbt bluetooth speaker earbuds with set the
    multiplatform game usb type-c hot-swappable multi-platform""".split()
)


@dataclass
class Example:
    text: str
    intent: str
    language: str
    source: str
    spans: list[tuple[int, int, str]] | None = field(default=None)  # None: details are not labelled


def load_intents(path: str | Path = INTENTS_FILE) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def short_name(name: str) -> str:
    """How a customer would say a long product name: brand and model words."""
    words = re.split(r"\s+", re.sub(r"[(\[].*?[)\]]|[–|-]\s.*$", " ", name).strip())
    kept: list[str] = []
    for word in words:
        if kept and word.lower().strip(",") in _GENERIC:
            break
        kept.append(word)
        if len(kept) == 4:
            break
    return " ".join(kept).strip(" ,-–") or name[:30]


def _fill(template: str, values: dict[str, str]) -> tuple[str, list[tuple[int, int, str]]]:
    """Replace {placeholders}, recording the exact character span of each value."""
    text, spans = "", []
    for piece in re.split(r"(\{[a-z]+\})", template):
        if piece.startswith("{") and piece.endswith("}"):
            kind = piece[1:-1]
            spans.append((len(text), len(text) + len(values[kind]), kind))
            text += values[kind]
        else:
            text += piece
    return text, spans


def _noise(text: str, spans: list, rng: random.Random, language: str) -> tuple[str, list]:
    """Everyday variation that keeps the spans valid: case, punctuation and polite words."""
    if language != "bn" and rng.random() < 0.35:
        text = text.lower()
    if rng.random() < 0.3:
        text = text.rstrip("?।.! ")
    if rng.random() < 0.12:
        prefix = {"en": "hi, ", "bn": "ভাই, ", "banglish": "vai, "}[language]
        text = prefix + text
        spans = [(a + len(prefix), b + len(prefix), k) for a, b, k in spans]
    if rng.random() < 0.08:
        text += {"en": " please", "bn": " প্লিজ", "banglish": " plz"}[language]
    return text, spans


def template_examples(product_names: list[str], per_template: int = 10, seed: int = 42, intents: dict | None = None,
                      held_out: dict | None = None) -> dict[str, list[Example]]:  # fmt: skip
    """``{"train": [...], "val": [...], "test": [...]}`` split by template.

    Which templates land in which part depends on ``per_template``, ``seed`` and the number of
    products. To get the parts a model was trained with, pass the values used in training.
    ``held_out`` receives the test templates of each ``(intent, language)``.
    """
    config = intents or load_intents()
    rng = random.Random(seed)
    splits: dict[str, list[Example]] = {"train": [], "val": [], "test": []}
    categories = config["categories"]
    for intent, by_language in config["intents"].items():
        for language, templates in by_language.items():
            order = list(templates)
            rng.shuffle(order)
            held = max(1, len(order) // 8)
            groups = {"test": order[:held], "val": order[held : 2 * held], "train": order[2 * held :]}
            if held_out is not None:
                held_out[intent, language] = groups["test"]
            for split, chosen in groups.items():
                for template in chosen:
                    for _ in range(per_template if "{" in template else max(1, per_template // 4)):
                        name = rng.choice(product_names) if product_names else "EWEADN E7"
                        name = short_name(name) if rng.random() < 0.85 else name
                        words = rng.choice(list(categories.values()))
                        pool = [w for w in words if (re.search(r"[a-z]", w) is None) == (language == "bn")] or words
                        number = str(rng.choice([500, 800, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 8000]))
                        if language == "bn" and rng.random() < 0.6:
                            number = number.translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))
                        values = {
                            "product": name,
                            "category": rng.choice(pool),
                            "order": rng.choice(["TT-", "tt", "#", ""]) + str(rng.randint(1000, 999999)),
                            "price": number,
                        }
                        text, spans = _fill(template, values)
                        text, spans = _noise(text, spans, rng, language)
                        splits[split].append(Example(text, intent, language, "template", spans))
    return splits


def ecom_examples(folder: str | Path, split: str, intents: dict | None = None) -> list[Example]:
    """The public Bangla e-commerce set (parquet files ``intent/{split}.parquet``)."""
    import pandas as pd

    mapping = (intents or load_intents())["label_map"]["bangla_ecom"]
    frame = pd.read_parquet(Path(folder) / "intent" / f"{split}.parquet")
    codes = {"bn": "bn", "bl": "banglish", "en": "en", "mx": "mixed"}
    return [
        Example(clean_text(row.text), mapping[row.intent], codes.get(row.script, "mixed"), "bangla_ecom")
        for row in frame.itertuples()
        if row.intent in mapping and clean_text(row.text)
    ]


def bitext_examples(csv_file: str | Path, per_label: int = 120, seed: int = 42,
                    intents: dict | None = None) -> list[Example]:  # fmt: skip
    import pandas as pd

    mapping = (intents or load_intents())["label_map"]["bitext"]
    frame = pd.read_csv(csv_file)
    out = []
    for label, intent in mapping.items():
        rows = frame[frame.intent == label]
        for text in rows.instruction.sample(min(per_label, len(rows)), random_state=seed):
            text = re.sub(r"\{\{Order Number\}\}", "TT-48213", str(text))
            text = clean_text(re.sub(r"\{\{.*?\}\}", "", text))
            if text:
                out.append(Example(text, intent, "en", "bitext"))
    return out


def snapshot(repo_folder: str | Path) -> Path:
    """The downloaded snapshot folder inside a Hugging Face cache entry."""
    found = sorted(Path(repo_folder).glob("snapshots/*"))
    if not found:
        raise FileNotFoundError(f"not downloaded: {repo_folder}")
    return found[-1]
