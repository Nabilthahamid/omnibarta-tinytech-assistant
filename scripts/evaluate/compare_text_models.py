#!/usr/bin/env python
"""Compare TF-IDF, BiLSTM, MuRIL, BanglaBERT and XLM-RoBERTa on identical data.

    python scripts/evaluate/compare_text_models.py            (run scripts/train/text_model.py first)

Writes reports/nlu_comparison.md with 95% bootstrap intervals and a confusion matrix.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from omnibarta import tracking  # noqa: E402
from omnibarta.config import apply_environment, hub_cache_dir, load_config  # noqa: E402
from omnibarta.metrics import save_metrics  # noqa: E402
from omnibarta.text import dataset, train as trainer  # noqa: E402
from omnibarta.text.model import BiLSTMEncoder  # noqa: E402
from omnibarta.text.model import NLU  # noqa: E402

SEEDS = (7, 123)  # extra XLM-RoBERTa runs beside the main seed-42 model


def interval(truth: list[str], guess: list[str], samples: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Macro-F1 with a 95% bootstrap interval."""
    truth_, guess_ = np.array(truth), np.array(guess)
    labels = sorted(set(truth))
    score = lambda i: f1_score(truth_[i], guess_[i], labels=labels, average="macro", zero_division=0)
    rng = np.random.default_rng(seed)
    values = [score(rng.integers(0, len(truth_), len(truth_))) for _ in range(samples)]
    return float(score(np.arange(len(truth_)))), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--no-mlflow", action="store_true", help="do not record the runs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    apply_environment(config)
    cache = hub_cache_dir(config)
    from transformers import AutoModel, AutoTokenizer

    ds = dataset.load(config)
    scratch = REPO / "models" / "nlu_compare"
    predictions: dict[str, dict[str, tuple[list[str], list]]] = {}

    def record(name: str, model, tokenizer) -> None:
        device = next(model.parameters()).device.type
        predictions[name] = {}
        for test, rows in ds.tests.items():
            logits, spans = trainer.predict(model, tokenizer, [e.text for e in rows], device)
            predictions[name][test] = ([ds.labels[i] for i in logits.argmax(-1).tolist()], spans)

    simple = trainer.baseline(ds.train, config.seed)
    predictions["TF-IDF + logistic regression"] = {
        t: ([str(p) for p in simple.predict([e.text for e in rows])], None) for t, rows in ds.tests.items()
    }

    runs = [("BiLSTM", None, config.seed, 2e-3, 10),
            ("MuRIL", "google/muril-base-cased", config.seed, 3e-5, args.epochs),
            ("BanglaBERT", "csebuetnlp/banglabert", config.seed, 3e-5, args.epochs),
            *[(f"XLM-RoBERTa seed {s}", "xlm-roberta-base", s, 3e-5, args.epochs) for s in SEEDS]]  # fmt: skip
    for name, source, seed, rate, epochs in runs:
        torch.manual_seed(seed)
        tokenizer = AutoTokenizer.from_pretrained(source or "xlm-roberta-base", cache_dir=cache, local_files_only=True)
        if source is None:
            encoder = BiLSTMEncoder(len(tokenizer))
        else:
            kwargs = {} if "banglabert" in source else {"add_pooling_layer": False}
            encoder = AutoModel.from_pretrained(source, cache_dir=cache, local_files_only=True, **kwargs)
        folder = scratch / name.replace(" ", "_")
        params = {"base_model": source or "BiLSTM", "epochs": epochs, "batch_size": args.batch, "learning_rate": rate,
                  "seed": seed, "train_sentences": len(ds.train)}  # fmt: skip
        tracked = argparse.Namespace(no_mlflow=args.no_mlflow, run_name=name)
        with tracking.training_run(tracked, "text-model-comparison", params) as run:
            model, _ = trainer.train_model(
                encoder, tokenizer, ds.train, ds.val, ds.labels, folder, epochs=epochs, batch=args.batch, lr=rate,
                seed=seed, on_epoch=lambda h: run.step(h["epoch"], {
                    "train_loss": h["train_loss"], "validation_accuracy": h["val"]["accuracy"],
                    "validation_macro_f1": h["val"]["macro_f1"]}))  # fmt: skip
            record(name, model, tokenizer)
            run.results({test: trainer.evaluate(ds.tests[test], found[0]) for test, found in predictions[name].items()})
        del model, encoder
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(folder)  # comparison weights are not kept

    main_model = NLU(REPO / "models" / "nlu", cache_dir=cache)
    record("XLM-RoBERTa seed 42 (used by the assistant)", main_model.model, main_model.tokenizer)

    lines = ["# Understanding models compared", "",
             f"Same {len(ds.train)} training and {len(ds.val)} validation sentences for every model; "
             f"transformers {args.epochs} epochs, best epoch by validation macro-F1.", ""]  # fmt: skip
    metrics: dict = {}
    for test, rows in ds.tests.items():
        truth = [e.intent for e in rows]
        languages = sorted({e.language for e in rows})
        lines += [f"## {test} (n = {len(rows)})", "",
                  "| model | accuracy | macro-F1 | 95% interval | " + " | ".join(f"F1 {x}" for x in languages) + " | slot F1 |",
                  "|" + "---|" * (5 + len(languages))]  # fmt: skip
        for name, by_test in predictions.items():
            guess, spans = by_test[test]
            scores = trainer.evaluate(rows, guess)
            value, low, high = interval(truth, guess)
            slot = trainer.slot_f1(rows, spans)["f1"] if spans and any(e.spans for e in rows) else None
            lines.append(f"| {name} | {scores['all']['accuracy']:.3f} | {value:.3f} | {low:.3f}–{high:.3f} | "
                         + " | ".join(f"{scores[x]['macro_f1']:.3f}" for x in languages)
                         + f" | {'-' if slot is None else f'{slot:.3f}'} |")  # fmt: skip
            metrics.setdefault(test, {})[name] = {**scores, "interval": [low, high], "slot_f1": slot}
        lines.append("")
    lines += ["## How to read this", "",
              "- Overlapping intervals mean the test cannot tell two models apart.",
              "- Template sentences share their style with training; the other sets are small or machine-generated.",
              "- BanglaBERT was used without its extra text normaliser. Real customer messages are still needed."]  # fmt: skip
    reports = config.paths.reports_root
    (reports / "nlu_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pooled_truth = [e.intent for rows in ds.tests.values() for e in rows]
    pooled_guess = [g for t in ds.tests for g in predictions["XLM-RoBERTa seed 42 (used by the assistant)"][t][0]]
    matrix = confusion_matrix(pooled_truth, pooled_guess, labels=ds.labels)
    figure, axis = plt.subplots(figsize=(9, 8))
    axis.imshow(matrix / matrix.sum(1, keepdims=True).clip(min=1), cmap="Blues")
    axis.set_xticks(range(len(ds.labels)), ds.labels, rotation=90)
    axis.set_yticks(range(len(ds.labels)), ds.labels)
    axis.set(xlabel="predicted", ylabel="true", title="Intent confusion, all test sets (row share)")
    for i in range(len(ds.labels)):
        for j in range(len(ds.labels)):
            if matrix[i, j]:
                axis.text(j, i, matrix[i, j], ha="center", va="center", fontsize=7,
                          color="white" if matrix[i, j] > 0.5 * matrix[i].sum() else "black")  # fmt: skip
    figure.tight_layout()
    (reports / "figures").mkdir(exist_ok=True)
    figure.savefig(reports / "figures" / "nlu_confusion.png", dpi=130)
    save_metrics(reports, "nlu_comparison", metrics)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
