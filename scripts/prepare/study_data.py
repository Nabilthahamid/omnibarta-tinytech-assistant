#!/usr/bin/env python
"""Study the support data and photos, and write the prepared splits.

    python scripts/prepare/study_data.py

Writes reports/support_data.md, reports/figures/support_*.png and data/prepared/support/.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from rapidfuzz import fuzz, process  # noqa: E402
from scipy.fft import dctn  # noqa: E402

from omnibarta.config import apply_environment, load_config  # noqa: E402
from omnibarta.language import bengali_ratio  # noqa: E402
from omnibarta.catalog import Catalog  # noqa: E402
from omnibarta.metrics import save_metrics  # noqa: E402
from omnibarta.text import dataset  # noqa: E402

LANGUAGES = ("bn", "en", "banglish", "mixed")
MINIMUM = 100  # training examples wanted per intent and language
MAX_HAMMING = 6  # photo hashes this close (of 64 bits) count as near-identical


def perceptual_hash(path: str | Path) -> int | None:
    """DCT perceptual hash. ``None`` for near-uniform images, which would all collide."""
    with Image.open(path) as image:
        image.draft("L", (64, 64))
        pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    if pixels.std() < 2.0:
        return None
    low = dctn(pixels, norm="ortho")[:8, :8].flatten()
    bits = low > np.median(low[1:])  # the constant term must not set the threshold
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def near_duplicate_pairs(hashes: Sequence[int], max_distance: int = MAX_HAMMING) -> list[tuple[int, int]]:
    """Every index pair within ``max_distance`` bits, found by multi-index hashing.

    Cutting 64 bits into ``max_distance + 1`` blocks guarantees that two hashes that close
    agree exactly on at least one block, so only such candidates are compared.
    """
    values = np.asarray(hashes, dtype=np.uint64)
    blocks = max_distance + 1
    edges = [round(i * 64 / blocks) for i in range(blocks + 1)]
    pairs: set[tuple[int, int]] = set()
    for low, high in zip(edges, edges[1:]):
        keys = (values >> np.uint64(low)) & np.uint64((1 << (high - low)) - 1)
        order = np.argsort(keys, kind="stable")
        boundaries = np.flatnonzero(np.diff(keys[order])) + 1
        for bucket in np.split(order, boundaries):
            for position, index in enumerate(bucket[:-1]):
                rest = bucket[position + 1 :]
                differing = values[rest] ^ values[index]
                distance = np.unpackbits(differing.view(np.uint8).reshape(len(rest), 8), axis=1).sum(axis=1)
                pairs.update(
                    (int(min(index, other)), int(max(index, other))) for other in rest[distance <= max_distance]
                )
    return sorted(pairs)


def main() -> int:
    config = load_config()
    apply_environment(config)
    ds = dataset.load(config)
    splits = {"train": ds.train, "validation": ds.val, **{f"test: {k}": v for k, v in ds.tests.items()}}
    prepared = config.paths.data_root / "prepared" / "support"
    prepared.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        safe = name.replace("test: ", "test_").replace(" ", "_").replace("(", "").replace(")", "")
        (prepared / f"{safe}.jsonl").write_text(
            "".join(json.dumps(asdict(e), ensure_ascii=False) + "\n" for e in rows), encoding="utf-8")  # fmt: skip
    (prepared / "rejected.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ds.rejected), encoding="utf-8")  # fmt: skip

    table = Counter((e.intent, e.language) for e in ds.train)
    gaps = [(i, l, table[i, l]) for i in ds.labels for l in LANGUAGES[:3] if table[i, l] < MINIMUM]
    lengths = {l: [len(e.text) for e in ds.train if e.language == l] for l in LANGUAGES}
    odd_script = [e for e in ds.train if (e.language == "bn" and (bengali_ratio(e.text) or 0) < 0.3)
                  or (e.language in ("en", "banglish") and (bengali_ratio(e.text) or 0) > 0.3)]  # fmt: skip
    bad_spans = sum(1 for rows in splits.values() for e in rows for a, b, _ in (e.spans or [])
                    if not (0 <= a < b <= len(e.text) and e.text[a:b].strip()))  # fmt: skip
    keys = {name: {dataset.key(e.text) for e in rows} for name, rows in splits.items()}
    leaks = sum(len(keys["train"] & found) for name, found in keys.items() if name != "train")
    sample = random.Random(config.seed).sample([e.text.lower() for e in ds.train], min(1500, len(ds.train)))
    similar = process.cdist(sample, sample, scorer=fuzz.ratio, score_cutoff=90)
    near = int((np.triu(similar, 1) > 0).any(axis=0).sum())

    catalog = config.paths.data_root / "catalog"
    products = Catalog(catalog / "catalog.db").all()
    photos = {p.product_id: [catalog / photo.file for photo in p.photos] for p in products}
    flat = [(pid, path) for pid, paths in photos.items() for path in paths]
    hashes = [(pid, h) for pid, path in flat if (h := perceptual_hash(path)) is not None]
    pairs = near_duplicate_pairs([h for _, h in hashes])
    shared = {tuple(sorted((hashes[a][0], hashes[b][0]))) for a, b in pairs if hashes[a][0] != hashes[b][0]}
    per_product = [len(v) for v in photos.values()]

    figures = config.paths.reports_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(ds.labels))
    for language in LANGUAGES:
        values = np.array([table[i, language] for i in ds.labels])
        axis.bar(ds.labels, values, bottom=bottom, label=language)
        bottom += values
    axis.set(title="Training sentences by intent and language", ylabel="sentences")
    axis.tick_params(axis="x", rotation=90)
    axis.legend()
    figure.tight_layout()
    figure.savefig(figures / "support_intents.png", dpi=120)
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.hist([v for v in lengths.values() if v], bins=30, stacked=True, label=[l for l, v in lengths.items() if v])
    left.set(title="Message length", xlabel="characters")
    left.legend()
    right.hist(per_product, bins=range(0, max(per_product) + 2))
    right.set(title="Photos per product", xlabel="photos", ylabel="products")
    figure.tight_layout()
    figure.savefig(figures / "support_lengths_photos.png", dpi=120)

    reasons = Counter((r["split"], r["reason"]) for r in ds.rejected)
    lines = ["# Support data: study and preparation", "", "## Splits", "", "| split | rows | " + " | ".join(LANGUAGES) + " |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    for name, rows in splits.items():
        count = Counter(e.language for e in rows)
        lines.append(f"| {name} | {len(rows)} | " + " | ".join(str(count[l]) for l in LANGUAGES) + " |")
    lines += ["", "Sources in training: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(e.source for e in ds.train).items())),
              "", "## Training sentences per intent", "", "![intents](figures/support_intents.png)", "",
              "| intent | " + " | ".join(LANGUAGES) + " |", "|---|---|---|---|---|"]  # fmt: skip
    lines += [f"| {i} | " + " | ".join(str(table[i, l]) for l in LANGUAGES) + " |" for i in ds.labels]
    lines += ["", f"Below {MINIMUM} examples (bn, en, banglish): " + (", ".join(f"{i}/{l} ({n})" for i, l, n in gaps) or "none"),
              "", "## Quality checks", "", "![lengths](figures/support_lengths_photos.png)", "",
              f"- Median length in characters: " + ", ".join(f"{l} {int(np.median(v))}" for l, v in lengths.items() if v),
              f"- Sentences whose script does not fit their language label: {len(odd_script)}",
              f"- Invalid detail spans: {bad_spans}",
              f"- Sentences shared between training and another split: {leaks}",
              f"- Near-duplicates (similarity 90 or more) in a sample of {len(sample)} training sentences: {near}",
              "", "## Rejected rows", "", "| split | reason | rows |", "|---|---|---|"]  # fmt: skip
    lines += [f"| {s} | {r} | {n} |" for (s, r), n in sorted(reasons.items())]
    lines += ["", "## Product photos", "",
              f"- {len(products)} products, {len(flat)} photos; {sum(n == 0 for n in per_product)} products without a photo, "
              f"{sum(n == 1 for n in per_product)} with one, {sum(n < 5 for n in per_product)} with fewer than five.",
              f"- Near-identical photo pairs: {len(pairs)}; product pairs sharing a near-identical photo: {len(shared)}.",
              "", "## Not done", "",
              "- A person has not reviewed 100 random rows per source.",
              "- There are no real customer messages, phone photos or voice queries yet (see data/collection/)."]  # fmt: skip
    (config.paths.reports_root / "support_data.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_metrics(config.paths.reports_root, "data", {"train": len(ds.train), "rejected": len(ds.rejected),
                 "leaks": leaks, "bad_spans": bad_spans, "gaps": len(gaps), "photos": len(flat)})  # fmt: skip
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
