#!/usr/bin/env python
"""Build the product image index, train the head if it helps, and write reports/vision.md.

    python scripts/train/photo_search.py
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from omnibarta.config import apply_environment, hub_cache_dir, load_config  # noqa: E402
from omnibarta.catalog import Catalog  # noqa: E402
from omnibarta.media import load_image  # noqa: E402
from omnibarta.vision import finetune  # noqa: E402
from omnibarta.metrics import save_metrics  # noqa: E402
from omnibarta.vision.search import ImageEncoder  # noqa: E402
from omnibarta.vision.search import ImageIndex, ImageSearch  # noqa: E402

logger = logging.getLogger("image_search")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--views", type=int, default=6, help="phone-like versions of every photo")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--index-only", action="store_true",
                        help="add new catalog photos to the search without retraining")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    apply_environment(config)
    root = config.paths.data_root / "catalog"
    pairs = [(p.product_id, root / photo.file) for p in Catalog(root / "catalog.db").all() for photo in p.photos]
    if not pairs:
        logger.error("no catalog photos; run scripts/prepare/get_products.py first")
        return 2
    encoder = ImageEncoder(cache_dir=hub_cache_dir(config))

    if args.index_only:
        output = REPO / "checkpoints" / "vision"
        old = ImageSearch(output, encoder)
        vectors = torch.cat([encoder([load_image(path) for _, path in pairs[i : i + 32]]) for i in range(0, len(pairs), 32)])
        if old.head is not None:
            vectors = old.head(vectors).detach()
        ImageIndex(vectors, [i for i, _ in pairs], old.index.thresholds).save(output / "index.pt", {"use_head": old.head is not None})
        print(f"index rebuilt: {len(pairs)} photos of {len({i for i, _ in pairs})} products")
        return 0
    originals, views, queries = [], [], []
    rng, query_rng = random.Random(config.seed), random.Random(config.seed + 1)
    for start in range(0, len(pairs), 32):
        images = [load_image(path) for _, path in pairs[start : start + 32]]
        pictures = [Image.fromarray(i) for i in images]
        originals.append(encoder(images))
        augmented = [finetune.phone_like(p, rng) for p in pictures for _ in range(args.views)]
        views.append(encoder(augmented).reshape(len(images), args.views, -1))
        queries.append(encoder([finetune.phone_like(p, query_rng) for p in pictures]))
        logger.info("encoded %d/%d photos", min(start + 32, len(pairs)), len(pairs))
    ids = [product for product, _ in pairs]
    photos = finetune.Photos(torch.cat(originals), torch.cat(views), torch.tensor(ids).numpy(),
                             finetune.choose_held_out(ids, config.seed))  # fmt: skip
    query_views = torch.cat(queries)

    device = encoder.device
    head = finetune.train_head(photos, steps=args.steps, seed=config.seed, device=device)
    zero = finetune.evaluate(photos, query_views, None)
    trained = finetune.evaluate(photos, query_views, head)
    # The head is kept only if it does better on real held-out photos without losing on phone-like ones.
    def mean_recall(r):
        return (r["metrics"]["held_out"]["recall_at_1"] + r["metrics"]["augmented"]["recall_at_1"]) / 2

    use_head = (trained["metrics"]["held_out"]["recall_at_1"] >= zero["metrics"]["held_out"]["recall_at_1"] - 0.005
                and mean_recall(trained) > mean_recall(zero))  # fmt: skip
    chosen = trained if use_head else zero
    thresholds, behaviour = finetune.calibrate(chosen["scores"])

    output = REPO / "checkpoints" / "vision"
    output.mkdir(parents=True, exist_ok=True)
    vectors = head(photos.originals).detach() if use_head else photos.originals
    if use_head:
        torch.save(head.state_dict(), output / "head.pt")
    ImageIndex(vectors, ids, thresholds).save(output / "index.pt", {"use_head": use_head})

    lines = ["# Product image search", "", f"Encoder: google/siglip2-base-patch16-224 (frozen). Photos: {len(pairs)}, "
             f"products: {len(set(ids))}.", "", "| test | model | queries | Recall@1 | Recall@5 |", "|---|---|---|---|---|"]  # fmt: skip
    for model_name, result in (("zero-shot", zero), ("trained head", trained)):
        lines += [f"| {k.replace('_', ' ')} | {model_name} | {v['queries']} | {v['recall_at_1']:.3f} | {v['recall_at_5']:.3f} |"
                  for k, v in result["metrics"].items()]  # fmt: skip
    lines += ["", f"Chosen: **{'trained head' if use_head else 'zero-shot'}**.", "", "## Answering behaviour", "",
              f"Thresholds: match score {thresholds.match_score:.3f}, margin {thresholds.margin:.3f}, floor {thresholds.floor:.3f}.", ""]  # fmt: skip
    lines += [f"- {k.replace('_', ' ')}: {v}" for k, v in behaviour.items()]
    lines += ["", "## How to read this", "",
              "- Held-out queries are real shop photos never used for training; many are close variants of the gallery photos.",
              "- Augmented queries are synthetic. Neither test uses real customer phone photos, which are still needed.",
              "- Thresholds were chosen on these same queries, so the answering figures are optimistic."]  # fmt: skip
    save_metrics(config.paths.reports_root, "vision", {"metrics": chosen["metrics"], "zero_shot": zero["metrics"],
                 "behaviour": {k.replace(" ", "_"): v for k, v in behaviour.items()}})  # fmt: skip
    config.paths.reports_root.mkdir(parents=True, exist_ok=True)
    (config.paths.reports_root / "vision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
