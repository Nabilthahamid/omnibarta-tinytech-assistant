#!/usr/bin/env python
"""Compare three ways of reading details: rules, the model with rules as backup, and the model alone.

    python scripts/evaluate/detail_reading.py

Writes reports/details.md.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from omnibarta.catalog import Catalog  # noqa: E402
from omnibarta.chat import details, matcher  # noqa: E402
from omnibarta.config import apply_environment, hub_cache_dir, load_config  # noqa: E402
from omnibarta.metrics import save_metrics  # noqa: E402
from omnibarta.text import examples as support_data  # noqa: E402
from omnibarta.text.model import NLU  # noqa: E402

METHODS = {"rules only": (False, True), "model + rules backup": (True, True), "model only": (True, False)}
FIELDS = ("product", "category", "budget", "order")


def probe(path: Path, products) -> list[dict]:
    """Hand-written messages; a product is given as a part of its name."""
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
            wanted = {p.product_id for p in products if r["product"] and r["product"].lower() in p.name.lower()}
            assert wanted or not r["product"], r
            rows.append({"text": r["text"], "product": wanted or None, "category": r["category"] or None,
                         "budget": float(r["budget"]) if r["budget"] else None, "order": r["order"] or None})  # fmt: skip
    return rows


def templates(products, categories, intents: dict, seed: int) -> list[dict]:
    """New phrasings (templates kept out of training) with the details known from how they were filled."""
    by_short: dict[str, set[int]] = {}
    for p in products:
        by_short.setdefault(support_data.short_name(p.name).lower(), set()).add(p.product_id)
        by_short.setdefault(p.name.lower(), set()).add(p.product_id)
    rows = []
    # the same settings as in training, so these phrasings were never trained on
    made = support_data.template_examples([p.name for p in products], support_data.PER_TEMPLATE, seed, intents)
    for e in made["test"]:
        if not e.spans:
            continue
        row = {"text": e.text, **{f: None for f in FIELDS}}
        for start, end, kind in e.spans:
            value = e.text[start:end]
            if kind == "product":
                row["product"] = by_short.get(value.strip().lower())
            elif kind == "category":
                row["category"] = matcher.category(value, categories)
            elif kind == "price":
                row["budget"] = float(matcher.normalise(value))
            else:
                row["order"] = "TT-" + "".join(c for c in matcher.normalise(value) if c.isdigit())
        rows.append(row)
    return rows


def score(rows, results) -> dict:
    out = {}
    for field in FIELDS:
        wanted = [(r, d) for r, d in zip(rows, results) if r[field] is not None]
        empty = [(r, d) for r, d in zip(rows, results) if r[field] is None]
        if field == "product":
            single = sum(d.product is not None and d.product.product_id in r[field] for r, d in wanted)
            top = sum(any(p.product_id in r[field] for p in ([d.product] if d.product else d.choices[:3])) for r, d in wanted)
            false = sum(d.product is not None for r, d in empty)
            out[field] = {"n": len(wanted), "correct": top, "exact": single, "false": false, "empty": len(empty)}
        else:
            right = sum(getattr(d, field) == r[field] for r, d in wanted)
            false = sum(getattr(d, field) is not None for r, d in empty)
            out[field] = {"n": len(wanted), "correct": right, "false": false, "empty": len(empty)}
    return out


def main() -> int:
    config = load_config()
    apply_environment(config)
    products = Catalog(config.paths.data_root / "catalog" / "catalog.db").all()
    intents = support_data.load_intents()
    categories = intents["categories"]
    names = matcher.ProductMatcher(products)
    model = NLU(REPO / "models" / "nlu", cache_dir=hub_cache_dir(config))
    sets = {"harder messages (developer-written)": probe(REPO / "configs" / "probes" / "details_probe.tsv", products),
            "new template phrasings": templates(products, categories, intents, config.seed)}  # fmt: skip
    lines = ["# Reading details: rules compared with the model", "",
             "'Correct' for a product means it is the one found or among the first three offered.", ""]
    metrics: dict = {}
    for name, rows in sets.items():
        slots = [model(r["text"]).slots for r in rows]
        lines += [f"## {name} (n = {len(rows)})", "",
                  "| method | detail | correct | of | exact single product | wrongly found |", "|---|---|---|---|---|---|"]  # fmt: skip
        wrong: list[str] = []
        for method, (use_model, use_rules) in METHODS.items():
            results = [details.extract(r["text"], s, names, categories, use_model, use_rules) for r, s in zip(rows, slots)]
            table = metrics.setdefault(name, {})[method] = score(rows, results)
            total = {k: sum(v[k] for v in table.values()) for k in ("correct", "n", "false")}
            for field, s in table.items():
                lines.append(f"| {method} | {field} | {s['correct']} | {s['n']} | {s.get('exact', '-')} | {s['false']} of {s['empty']} |")
            lines.append(f"| **{method}** | **all** | **{total['correct']}** | **{total['n']}** | | **{total['false']}** |")
            if method == "model + rules backup" and "harder" in name:
                for r, d in zip(rows, results):
                    for field in FIELDS:
                        got = ([d.product] if d.product else d.choices[:3]) if field == "product" else getattr(d, field)
                        ok = (any(p.product_id in r[field] for p in got) if field == "product" else got == r[field]) if r[field] else (
                            d.product is None if field == "product" else got is None)  # fmt: skip
                        if not ok:
                            shown = [p.name for p in got] if field == "product" else got
                            wrong.append(f"- {r['text']!r}: {field} -> {shown}")
        lines.append("")
        if wrong:
            lines += ["Mistakes of the model with rules backup:", "", *wrong, ""]
    lines += ["## How to read this", "",
              "- All messages were written by the developer; none is from a customer.",
              "- After the first run, five missing product-type labels were added to the harder messages, and one bug it "
              "showed was fixed ('1,500' read as 500). The harder-message score is therefore slightly optimistic.",
              "- Template phrasings use the same word list for product types as the rules, which favours the rules."]
    (config.paths.reports_root / "details.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_metrics(config.paths.reports_root, "details", metrics)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
