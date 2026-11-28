#!/usr/bin/env python
"""Collect the shop's products and photos into data/catalog/.

    python scripts/prepare/get_products.py --url https://tinytechbd.com

Re-running refreshes prices and stock and downloads only new photos. Outputs:
    data/catalog/catalog.db       product facts (SQLite)
    data/catalog/products.jsonl   the same, one product per line
    data/catalog/photos/{id}/     checked product photos
    reports/catalog.md            counts and gaps to fix
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from omnibarta.catalog import Catalog, Photo, Product, Shop, summary  # noqa: E402
from omnibarta.config import load_config, utf8_output  # noqa: E402

logger = logging.getLogger("catalog")


def known_photos(path: Path) -> dict[str, Photo]:
    """Photos saved by an earlier run, so they are not downloaded again."""
    found: dict[str, Photo] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            for photo in Product.model_validate_json(line).photos:
                found[photo.url] = photo
    return found


def write_jsonl(path: Path, products: list[Product]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(p.model_dump_json() + "\n" for p in products), encoding="utf-8")
    temporary.replace(path)


def report(stats: dict, errors: list[str], url: str) -> str:
    lines = ["# Product catalog", "", f"Source: {url}", "", "| measure | count |", "|---|---|"]
    lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in stats.items() if k != "per_category"]
    lines += ["", "| category | products |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in stats["per_category"].items()]
    if errors:
        lines += ["", f"## Problems ({len(errors)})", ""] + [f"- {e}" for e in errors[:100]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, shop: Shop | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="https://tinytechbd.com", help="the shop's address (WooCommerce)")
    parser.add_argument("--delay", type=float, default=0.5, help="seconds between requests")
    parser.add_argument("--no-variations", action="store_true", help="skip per-colour price, stock and photos")
    parser.add_argument("--output", type=Path, help="default: <data_root>/catalog")
    parser.add_argument("--config")
    args = parser.parse_args(argv)
    utf8_output()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    output = args.output or config.paths.data_root / "catalog"
    output.mkdir(parents=True, exist_ok=True)
    shop = shop or Shop(args.url, args.delay)

    jsonl = output / "products.jsonl"
    known = known_photos(jsonl)
    try:
        products = shop.products()
    except (OSError, ValueError) as error:
        logger.error("could not read the product list: %s", error)
        return 1
    if not products:
        logger.error("the shop returned no products; the old catalog was left unchanged")
        return 1

    errors: list[str] = []
    for number, product in enumerate(products, start=1):
        if not args.no_variations:
            errors += shop.fill_variations(product)
        errors += shop.download_photos(product, output, known)
        if number % 20 == 0 or number == len(products):
            logger.info("%d/%d products, %d problems", number, len(products), len(errors))
            write_jsonl(jsonl, products)  # progress is kept if the run is stopped

    write_jsonl(jsonl, products)
    catalog = Catalog(output / "catalog.db")
    catalog.save(products)
    catalog.close()
    stats = summary(products)
    config.paths.reports_root.mkdir(parents=True, exist_ok=True)
    (config.paths.reports_root / "catalog.md").write_text(report(stats, errors, args.url), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"problems: {len(errors)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
