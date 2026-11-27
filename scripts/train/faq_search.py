#!/usr/bin/env python
"""Fine-tune the answer search and compare it with keyword search and the untrained model.

    python scripts/train/faq_search.py
    python scripts/train/faq_search.py --epochs 4 --lr 5e-5 --output models/experiments/faq-lr5e-5

Writes models/faq/ and reports/retrieval.md, and records the run in MLflow.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

import torch  # noqa: E402
import yaml  # noqa: E402

from omnibarta import tracking  # noqa: E402
from omnibarta.config import apply_environment, hub_cache_dir, load_config  # noqa: E402
from omnibarta.metrics import save_metrics  # noqa: E402
from omnibarta.text import faq  # noqa: E402

EPOCHS, BATCH = 6, 32
STYLES = ("en", "bn", "banglish")


def scores_for(model, passages, texts):
    """``[questions, passages]``: each answer is indexed in all three styles; the best one counts."""
    with torch.inference_mode():
        queries = model(texts)
        return torch.stack([queries @ model([p.answers[s] for p in passages], "passage").T for s in STYLES]).amax(0).cpu()


def choose_threshold(questions, scores) -> float:
    """Best balance (mean of the two accept/reject rates) on validation questions."""
    top = scores.max(dim=1).values.tolist()
    known = [s for q, s in zip(questions, top) if q.passage]
    unknown = [s for q, s in zip(questions, top) if not q.passage]
    best = max(sorted(set(top)), key=lambda t: sum(s >= t for s in known) / len(known) + sum(s < t for s in unknown) / len(unknown))
    return float(best) - 1e-4


def measure(questions, passages, scores, threshold) -> dict:
    keys = [p.key for p in passages]

    def block(index):
        known = [i for i in index if questions[i].passage]
        unknown = [i for i in index if not questions[i].passage]
        # a tie counts against the model: an all-zero keyword score is not a hit
        ranks = [int((scores[i] >= scores[i][keys.index(questions[i].passage)]).sum()) for i in known]
        rejected = [i for i in index if threshold is not None and float(scores[i].max()) < threshold]
        right = sum(not questions[i].passage for i in rejected)
        out = {"known": len(known), "recall@1": round(sum(r == 1 for r in ranks) / max(1, len(ranks)), 4),
               "recall@5": round(sum(r <= 5 for r in ranks) / max(1, len(ranks)), 4),
               "mrr": round(sum(1 / r for r in ranks) / max(1, len(ranks)), 4)}  # fmt: skip
        if threshold is not None:
            out.update({"unknown": len(unknown), "no_answer_precision": round(right / max(1, len(rejected)), 4),
                        "no_answer_recall": round(right / max(1, len(unknown)), 4),
                        "known_correct_and_answered": round(sum(
                            float(scores[i].max()) >= threshold and keys[int(scores[i].argmax())] == questions[i].passage
                            for i in known) / max(1, len(known)), 4)})  # fmt: skip
        return out

    result = {"all": block(range(len(questions)))}
    for language in ("bn", "en", "banglish"):
        result[language] = block([i for i, q in enumerate(questions) if q.language == language])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--lr", type=float, default=5e-5, help="learning rate")
    tracking.add_arguments(parser)
    args = parser.parse_args(argv)
    begun = time.time()
    config = load_config()
    apply_environment(config)
    if not args.no_mlflow:
        tracking.check_server()
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    policies = yaml.safe_load((REPO / "configs" / "policies.yaml").read_text(encoding="utf-8"))
    passages, questions = faq.load_faq(REPO / "configs" / "faq.yaml", policies)
    parts = faq.split_questions(questions, config.seed)
    keys = [p.key for p in passages]
    test, val = parts["test"], parts["val"]
    results = {}

    documents = {s: [p.answers[s] for p in passages] for s in STYLES}
    keyword = torch.tensor([[faq.bm25_scores(q.text, documents[s]) for s in STYLES] for q in test]).amax(1)
    results["keyword search (BM25)"] = measure(test, passages, keyword, None)
    model = faq.load_encoder(faq.MODEL, hub_cache_dir(config))
    before = scores_for(model, passages, [q.text for q in val])
    results["multilingual-e5-small, untrained"] = measure(
        test, passages, scores_for(model, passages, [q.text for q in test]), choose_threshold(val, before))  # fmt: skip

    known = [q for q in parts["train"] if q.passage]
    unknown = [q for q in parts["train"] if not q.passage]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    best, best_state, curve = -1.0, None, []
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(known)
        for start in range(0, len(known), args.batch):
            batch = known[start : start + args.batch]
            others = random.sample(unknown, min(8, len(unknown)))
            queries = model([q.text for q in batch])
            target = torch.tensor([keys.index(q.passage) for q in batch], device=queries.device)
            style = random.choice(STYLES)
            loss = faq.retrieval_loss(queries, model(documents[style], "passage"), target, model([q.text for q in others]))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        scores = scores_for(model, passages, [q.text for q in val])
        threshold = choose_threshold(val, scores)
        check = measure(val, passages, scores, threshold)["all"]
        quality = check["known_correct_and_answered"] + check["no_answer_recall"]
        print(f"epoch {epoch + 1}: loss {loss.item():.3f} validation {check}", flush=True)
        curve.append((epoch + 1, {"train_loss": loss.item(), "validation": check}))
        if quality >= best:
            best, best_threshold = quality, threshold
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    results["multilingual-e5-small, fine-tuned"] = measure(
        test, passages, scores_for(model, passages, [q.text for q in test]), best_threshold)  # fmt: skip

    output, reports = tracking.destinations(args, REPO / "models" / "faq", config.paths.reports_root)
    model.encoder.save_pretrained(output)
    model.tokenizer.save_pretrained(output)
    (output / "meta.json").write_text(json.dumps({"threshold": best_threshold, "base": faq.MODEL}), encoding="utf-8")

    lines = ["# Shop answer search", "", f"{len(passages)} answers; questions: train {len(parts['train'])}, "
             f"validation {len(val)}, test {len(test)}. Threshold chosen on validation: {best_threshold:.3f}.", "",
             "| model | language | known | Recall@1 | MRR | no-answer precision | no-answer recall | right and answered |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, by_language in results.items():
        for language, s in by_language.items():
            lines.append(f"| {name} | {language} | {s['known']} | {s['recall@1']:.3f} | {s['mrr']:.3f} | "
                         f"{s.get('no_answer_precision', '-')} | {s.get('no_answer_recall', '-')} | "
                         f"{s.get('known_correct_and_answered', '-')} |")  # fmt: skip
    lines += ["", "## How to read this", "",
              "- All questions were written by the developer, and test questions are new sentences on known topics.",
              f"- With only {len(passages)} answers, Recall@5 is not informative; Recall@1 is the useful number.",
              "- BGE-M3 was not compared. Real customer questions are still needed."]  # fmt: skip
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "retrieval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_metrics(reports, "retrieval", {"results": results, "threshold": best_threshold})
    params = {"base_model": faq.MODEL, "epochs": args.epochs, "batch_size": args.batch, "learning_rate": args.lr,
              "weight_decay": 0.01, "seed": config.seed, "train_questions": len(parts["train"])}
    with tracking.training_run(args, "faq-search", params, started=begun) as run:
        for epoch, values in curve:
            run.step(epoch, values)
        run.results({"test": results, "threshold": best_threshold})
        for name in ("config.json", "model.safetensors", "tokenizer.json", "meta.json"):
            run.files(output / name, folder="model")
        run.files(reports / "retrieval.md", folder="reports")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
