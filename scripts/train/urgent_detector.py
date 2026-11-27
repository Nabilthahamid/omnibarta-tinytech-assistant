#!/usr/bin/env python
"""Train the urgent-case detector and compare it with the rules.

    python scripts/train/urgent_detector.py

Writes models/escalation.joblib and reports/escalation.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from omnibarta import tracking  # noqa: E402
from omnibarta.config import apply_environment, load_config  # noqa: E402
from omnibarta.metrics import save_metrics  # noqa: E402
from omnibarta.text import dataset, escalation  # noqa: E402


MAX_FALSE_ALARMS = 0.02


def scores(truth: list[int], guess: list[int]) -> dict:
    hit = sum(t and g for t, g in zip(truth, guess))
    return {"urgent": sum(truth), "other": len(truth) - sum(truth), "recall": round(hit / max(1, sum(truth)), 4),
            "precision": round(hit / max(1, sum(guess)), 4),
            "false_alarm_rate": round(sum(g and not t for t, g in zip(truth, guess)) / max(1, len(truth) - sum(truth)), 4)}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strength", type=float, default=4.0, help="logistic regression C")
    parser.add_argument("--max-false-alarms", type=float, default=MAX_FALSE_ALARMS)
    tracking.add_arguments(parser)
    args = parser.parse_args(argv)
    begun = time.time()
    config = load_config()
    apply_environment(config)
    ds = dataset.load(config)
    parts = escalation.examples(ds.train + ds.val, config.seed)
    model = escalation.train_classifier(parts["train"], config.seed, args.strength)
    probability = lambda rows: model.predict_proba([r[0].lower() for r in rows])[:, 1]

    # A false alarm opens a complaint for an ordinary question, so the threshold is the lowest one that
    # raises at most 2% false alarms on validation. Recall is whatever that leaves, and is reported.
    calm = probability([r for r in parts["val"] if not r[1]])
    threshold = float(np.quantile(calm, 1 - args.max_false_alarms))
    with (REPO / "configs" / "probes" / "escalation_probe.tsv").open(encoding="utf-8", newline="") as handle:
        probe = [(r["text"], int(r["urgent"]), r["language"]) for r in csv.DictReader(handle, delimiter="\t")]

    results = {}
    for name, rows in (("held-out sentences", parts["test"]), ("developer probe", probe)):
        truth = [r[1] for r in rows]
        by_rule = [int(escalation.rules(r[0]) is not None) for r in rows]
        by_model = [int(p >= threshold) for p in probability(rows)]
        either = [int(a or b) for a, b in zip(by_rule, by_model)]
        results[name] = {"rules": scores(truth, by_rule), "classifier": scores(truth, by_model),
                         "rules or classifier": scores(truth, either)}  # fmt: skip

    folder, reports = tracking.destinations(args, REPO / "models", config.paths.reports_root)
    output = folder / "escalation.joblib"
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold}, output)
    lines = ["# Urgent-case detector", "", f"Classifier threshold (validation): {threshold:.3f}.", "",
             "| test set | method | urgent | other | recall | precision | false alarms |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for test, by_method in results.items():
        lines += [f"| {test} | {m} | {s['urgent']} | {s['other']} | {s['recall']:.3f} | {s['precision']:.3f} | "
                  f"{s['false_alarm_rate']:.3f} |" for m, s in by_method.items()]  # fmt: skip
    lines += ["", "## How to read this", "",
              "- The urgent sentences and the probe were written by the developer; the rules were written knowing the same topics.",
              "- Treat these numbers as optimistic until real customer messages are tested."]  # fmt: skip
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "escalation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_metrics(reports, "escalation", {"results": results, "threshold": threshold})
    params = {"model": "character n-grams + logistic regression", "C": args.strength,
              "max_false_alarms": args.max_false_alarms, "seed": config.seed, "train_sentences": len(parts["train"])}
    with tracking.training_run(args, "urgent-detector", params, started=begun) as run:
        run.results({"test": results, "threshold": threshold})
        run.files(output, folder="model")
        run.files(reports / "escalation.md", folder="reports")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
