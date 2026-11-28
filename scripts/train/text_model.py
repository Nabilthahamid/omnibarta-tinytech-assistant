#!/usr/bin/env python
"""Train the intent and detail model and write reports/nlu.md.

    python scripts/train/text_model.py
    python scripts/train/text_model.py --epochs 4 --lr 1e-5 --output models/experiments/text-lr1e-5

The run is recorded in MLflow (start it first: docker compose up -d mlflow).

Needs the catalog (scripts/prepare/get_products.py) and, in the Hugging Face cache:
xlm-roberta-base, nafiullah/bangla-ecom-voice-decisions and the Bitext support dataset.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

import torch  # noqa: E402

from omnibarta import tracking  # noqa: E402
from omnibarta.config import apply_environment, hub_cache_dir, load_config  # noqa: E402
from omnibarta.metrics import save_metrics  # noqa: E402
from omnibarta.text import dataset  # noqa: E402
from omnibarta.text import train as trainer  # noqa: E402
from omnibarta.text.examples import PER_TEMPLATE  # noqa: E402

logger = logging.getLogger("train_nlu")
ENCODER = "xlm-roberta-base"


def table(results: dict[str, dict[str, dict]]) -> list[str]:
    lines = ["| test set | model | language | n | accuracy | macro-F1 |", "|---|---|---|---|---|---|"]
    for test, by_model in results.items():
        for model, scores in by_model.items():
            lines += [f"| {test} | {model} | {lang} | {s['n']} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} |"
                      for lang, s in scores.items()]  # fmt: skip
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--per-template", type=int, default=PER_TEMPLATE)
    parser.add_argument("--lr", type=float, default=3e-5, help="learning rate")
    tracking.add_arguments(parser)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    apply_environment(config)
    if not args.no_mlflow:
        tracking.check_server()
    cache = hub_cache_dir(config)
    ds = dataset.load(config, args.per_template)
    labels, train, val, tests = ds.labels, ds.train, ds.val, ds.tests
    logger.info("train %d, validation %d, rejected %d, tests %s", len(train), len(val), len(ds.rejected),
                {k: len(v) for k, v in tests.items()})  # fmt: skip

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ENCODER, cache_dir=cache, local_files_only=True)
    encoder = AutoModel.from_pretrained(ENCODER, cache_dir=cache, local_files_only=True, add_pooling_layer=False)
    output, reports = tracking.destinations(args, REPO / "models" / "nlu", config.paths.reports_root)
    params = {"base_model": ENCODER, "epochs": args.epochs, "batch_size": args.batch, "learning_rate": args.lr,
              "weight_decay": 0.01, "templates_per_phrase": args.per_template, "seed": config.seed,
              "train_sentences": len(train), "validation_sentences": len(val)}
    with tracking.training_run(args, "text-model", params) as run:
        model, meta = trainer.train_model(encoder, tokenizer, train, val, labels, output,
                                          epochs=args.epochs, batch=args.batch, lr=args.lr, seed=config.seed,
                                          on_epoch=lambda h: run.step(h["epoch"], {
                                              "train_loss": h["train_loss"], "validation_accuracy": h["val"]["accuracy"],
                                              "validation_macro_f1": h["val"]["macro_f1"]}))  # fmt: skip
        device = next(model.parameters()).device.type
        simple = trainer.baseline(train, config.seed)

        results, slots, mistakes = {}, {}, []
        for name, rows in tests.items():
            texts = [e.text for e in rows]
            logits, spans = trainer.predict(model, tokenizer, texts, device)
            guess = [labels[i] for i in logits.argmax(-1).tolist()]
            results[name] = {"TF-IDF baseline": trainer.evaluate(rows, [str(p) for p in simple.predict(texts)]),
                             "XLM-RoBERTa (trained)": trainer.evaluate(rows, guess)}  # fmt: skip
            if any(e.spans for e in rows):
                slots[name] = trainer.slot_f1(rows, spans)
            if "probe" in name:
                mistakes = [f"{e.text} | expected {e.intent}, got {g}" for e, g in zip(rows, guess) if e.intent != g]

        report = ["# Understanding model", "", f"Encoder: {ENCODER}. Training sentences: {len(train)}.", "",
                  *table(results), "", "## Detail extraction (exact match)", "",
                  "| test set | details | precision | recall | F1 |", "|---|---|---|---|---|"]  # fmt: skip
        report += [f"| {k} | {v['details']} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |" for k, v in slots.items()]
        report += ["", "## Mistakes on the shop probe", "", *[f"- {m}" for m in mistakes], "",
                   "## How to read this", "",
                   "- Template sentences share their style with the training data, so that score is optimistic.",
                   "- The public test set is mostly machine-generated and not about computer accessories.",
                   "- The shop probe is small and was written by the developer. Real customer messages are still needed."]  # fmt: skip
        reports.mkdir(parents=True, exist_ok=True)
        (reports / "nlu.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        meta.update(results=results, slots=slots)
        save_metrics(reports, "nlu", {"results": results, "slots": slots})
        (output / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        run.results({"test": results, "details": slots})
        run.files(output / "model.pt", output / "meta.json", folder="model")
        run.files(reports / "nlu.md", reports / "metrics" / "nlu.json", folder="reports")
    print("\n".join(report))
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
