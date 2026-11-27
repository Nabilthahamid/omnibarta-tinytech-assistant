"""Train the joint model, compare it with a TF-IDF baseline, and calibrate its confidence."""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch

from omnibarta.text.examples import Example
from omnibarta.text.model import IGNORE, JointNLU, align_tags, decode_spans

logger = logging.getLogger(__name__)


def encode(tokenizer, examples: list[Example], labels: list[str], max_length: int = 64) -> list[dict]:
    rows = []
    for example in examples:
        enc = tokenizer(example.text, truncation=True, max_length=max_length, return_offsets_mapping=True)
        rows.append({"input_ids": enc["input_ids"], "tags": align_tags(enc["offset_mapping"], example.spans),
                     "intent": labels.index(example.intent)})  # fmt: skip
    return rows


def collate(rows: list[dict], pad_id: int, device: str) -> dict:
    longest = max(len(r["input_ids"]) for r in rows)
    pad = lambda key, value: torch.tensor([r[key] + [value] * (longest - len(r[key])) for r in rows], device=device)
    return {
        "input_ids": pad("input_ids", pad_id),
        "attention_mask": torch.tensor(
            [[1] * len(r["input_ids"]) + [0] * (longest - len(r["input_ids"])) for r in rows], device=device
        ),
        "tags": pad("tags", IGNORE),
        "intent": torch.tensor([r["intent"] for r in rows], device=device),
    }


def autocast(device: str):
    return torch.autocast("cuda", dtype=torch.float16) if device.startswith("cuda") else torch.autocast("cpu", enabled=False)


@torch.inference_mode()
def predict(model, tokenizer, texts: list[str], device: str, batch: int = 64, max_length: int = 64):
    """Intent logits ``[N, intents]`` and detail spans for each text."""
    model.eval()
    logits, spans = [], []
    for start in range(0, len(texts), batch):
        enc = tokenizer(texts[start : start + batch], truncation=True, max_length=max_length, padding=True,
                        return_offsets_mapping=True, return_tensors="pt")  # fmt: skip
        offsets = enc.pop("offset_mapping").tolist()
        # BERT-style tokenizers also return token_type_ids, which a single sentence does not need
        enc = {k: enc[k].to(device) for k in ("input_ids", "attention_mask")}
        with autocast(device):
            out = model(**enc)
        logits.append(out["intent_logits"].float().cpu())
        for text, off, tags in zip(texts[start : start + batch], offsets, out["tag_logits"].argmax(-1).tolist()):
            spans.append(decode_spans(text, [tuple(o) for o in off], tags))
    return torch.cat(logits), spans


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """One number that makes confidence match accuracy on validation data."""
    candidates = np.linspace(0.5, 4.0, 71)
    losses = [float(torch.nn.functional.cross_entropy(logits / t, targets)) for t in candidates]
    return float(candidates[int(np.argmin(losses))])


def evaluate(examples: list[Example], predicted: list[str]) -> dict:
    """Accuracy and macro-F1, overall and per language."""
    from sklearn.metrics import accuracy_score, f1_score

    def score(index: list[int]) -> dict:
        truth = [examples[i].intent for i in index]
        guess = [predicted[i] for i in index]
        return {"n": len(index), "accuracy": round(accuracy_score(truth, guess), 4),
                "macro_f1": round(f1_score(truth, guess, average="macro", labels=sorted(set(truth)), zero_division=0), 4)}  # fmt: skip

    result = {"all": score(list(range(len(examples))))}
    for language in sorted({e.language for e in examples}):
        result[language] = score([i for i, e in enumerate(examples) if e.language == language])
    return result


def slot_f1(examples: list[Example], predicted: list[list[tuple[str, str]]]) -> dict:
    """Exact-match F1 of (type, text) pairs on sentences that have labelled details."""
    hit = guessed = actual = 0
    for example, spans in zip(examples, predicted):
        if example.spans is None:
            continue
        truth = {(k, example.text[a:b].strip()) for a, b, k in example.spans}
        guess = set(spans)
        hit, guessed, actual = hit + len(truth & guess), guessed + len(guess), actual + len(truth)
    precision, recall = hit / max(1, guessed), hit / max(1, actual)
    return {"details": actual, "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(2 * precision * recall / max(1e-9, precision + recall), 4)}  # fmt: skip


def baseline(train: list[Example], seed: int = 42):
    """Character n-gram TF-IDF with logistic regression."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
        ("logreg", LogisticRegression(max_iter=2000, C=4.0, random_state=seed)),
    ])  # fmt: skip
    return model.fit([e.text for e in train], [e.intent for e in train])


def train_model(
    encoder, tokenizer, train: list[Example], val: list[Example], labels: list[str], output: Path,
    epochs: int = 4, batch: int = 32, lr: float = 3e-5, seed: int = 42, device: str | None = None, on_epoch=None,
) -> tuple[JointNLU, dict]:  # fmt: skip
    """Fine-tune, keep the epoch with the best validation macro-F1, and save it."""
    random.seed(seed)
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = JointNLU(encoder, len(labels)).to(device)
    rows = encode(tokenizer, train, labels)
    steps = epochs * ((len(rows) + batch - 1) // batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, lr, total_steps=steps, pct_start=0.1, anneal_strategy="linear"
    )
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))
    best, history = -1.0, []
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        random.shuffle(rows)
        total, started = 0.0, time.time()
        for start in range(0, len(rows), batch):
            data = collate(rows[start : start + batch], tokenizer.pad_token_id, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                loss = model(**data)["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("training loss is not finite")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += float(loss.detach()) * len(data["intent"])
        logits, _ = predict(model, tokenizer, [e.text for e in val], device)
        scores = evaluate(val, [labels[i] for i in logits.argmax(-1).tolist()])
        history.append({"epoch": epoch + 1, "train_loss": round(total / len(rows), 4), "val": scores["all"],
                        "seconds": round(time.time() - started)})  # fmt: skip
        logger.info("epoch %s", history[-1])
        if on_epoch:
            on_epoch(history[-1])
        if scores["all"]["macro_f1"] > best:
            best = scores["all"]["macro_f1"]
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                       output / "model.pt")  # fmt: skip
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in torch.load(output / "model.pt", weights_only=True).items()})  # fmt: skip
    logits, _ = predict(model, tokenizer, [e.text for e in val], device)
    temperature = fit_temperature(logits, torch.tensor([labels.index(e.intent) for e in val]))
    meta = {"labels": labels, "temperature": temperature, "history": history}
    (output / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model, meta
