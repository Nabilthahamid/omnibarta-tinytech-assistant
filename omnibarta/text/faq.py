"""Find the shop answer for a question in any language style, or say there is none.

A small multilingual bi-encoder is fine-tuned so that a question lands near its answer
passage. Below a similarity threshold the answer is 'unknown'; nothing is invented.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from torch import nn

from omnibarta.language import bengali_ratio

MODEL = "intfloat/multilingual-e5-small"
TEMPERATURE = 0.05


@dataclass(frozen=True)
class Passage:
    key: str
    answers: dict[str, str]  # en, bn, banglish


@dataclass(frozen=True)
class Question:
    text: str
    passage: str | None  # None: the shop has no answer
    language: str


def question_language(text: str) -> str:
    """Language of a question in configs/faq.yaml (they are written in one style each)."""
    if (bengali_ratio(text) or 0.0) > 0.5:
        return "bn"
    banglish = r"\b(ki|koto|kothay|apnader|korbo|dite|lagbe|hobe|den|ache|ke|koyta|kivabe|diben|pathan|koren|shekhan|bolen)\b"
    return "banglish" if re.search(banglish, text.lower()) else "en"


def load_faq(path: str | Path, policies: dict) -> tuple[list[Passage], list[Question]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    charge, contact = policies["delivery_charge_bdt"], policies["contact"]
    values = {"return_days": policies["return_period_days"], "warranty_years": policies["warranty_period_years"],
              "delivery_days": policies["delivery_time_days"], "inside": f"৳{charge['inside_dhaka']}",
              "outside": f"৳{charge['outside_dhaka']}", **{k: contact[k] for k in ("hotline", "email", "whatsapp", "facebook")}}  # fmt: skip
    passages, questions = [], []
    for key, spec in raw["passages"].items():
        passages.append(Passage(key, {lang: text.format(**values) for lang, text in spec["answer"].items()}))
        questions += [Question(q, key, question_language(q)) for q in spec["questions"]]
    questions += [Question(q, None, question_language(q)) for q in raw["unanswerable"]]
    return passages, questions


def split_questions(questions: list[Question], seed: int = 42) -> dict[str, list[Question]]:
    """60/20/20 by sentence, separately for every (passage, language), so each part covers all."""
    groups: dict[tuple, list[Question]] = {}
    for q in questions:
        groups.setdefault((q.passage, q.language), []).append(q)
    rng, parts = random.Random(seed), {"train": [], "val": [], "test": []}
    for key in sorted(groups, key=str):
        rows = groups[key][:]
        rng.shuffle(rows)
        cut = max(1, round(0.2 * len(rows)))
        parts["test"] += rows[:cut]
        parts["val"] += rows[cut : 2 * cut]
        parts["train"] += rows[2 * cut :]
    return parts


class BiEncoder(nn.Module):
    """Mean-pooled, normalised sentence vectors from an E5 encoder."""

    def __init__(self, encoder: nn.Module, tokenizer) -> None:
        super().__init__()
        self.encoder, self.tokenizer = encoder, tokenizer

    def forward(self, texts: list[str], kind: str = "query") -> torch.Tensor:
        """``[B]`` strings -> ``[B, D]`` unit vectors."""
        device = next(self.encoder.parameters()).device
        batch = self.tokenizer([f"{kind}: {t}" for t in texts], padding=True, truncation=True, max_length=96,
                               return_tensors="pt").to(device)  # fmt: skip
        hidden = self.encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return nn.functional.normalize(pooled.float(), dim=-1)


def load_encoder(source: str | Path, cache_dir=None, device: str | None = None) -> BiEncoder:
    from transformers import AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kwargs = {} if Path(source).is_dir() else {"cache_dir": cache_dir, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    return BiEncoder(AutoModel.from_pretrained(source, **kwargs), tokenizer).to(device).eval()


def retrieval_loss(queries: torch.Tensor, passages: torch.Tensor, target: torch.Tensor,
                   unknown: torch.Tensor | None = None, margin: float = 0.5) -> torch.Tensor:  # fmt: skip
    """Each question against every passage; unanswerable questions are pushed below ``margin``.

    ``queries [B, D]``, ``passages [P, D]``, ``target [B]``, ``unknown [U, D]``.
    """
    loss = nn.functional.cross_entropy(queries @ passages.T / TEMPERATURE, target)
    if unknown is not None and len(unknown):
        loss = loss + 5.0 * torch.relu((unknown @ passages.T).max(dim=1).values - margin).mean()
    return loss


def bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Keyword baseline over words."""
    words = lambda text: re.findall(r"[a-z0-9]+|[ঀ-৿]+", text.lower())
    docs = [Counter(words(d)) for d in documents]
    average = sum(sum(d.values()) for d in docs) / max(1, len(docs))
    scores = [0.0] * len(docs)
    for term in set(words(query)):
        found = sum(term in d for d in docs)
        idf = math.log(1 + (len(docs) - found + 0.5) / (found + 0.5))
        for i, d in enumerate(docs):
            scores[i] += idf * d[term] * (k1 + 1) / (d[term] + k1 * (1 - b + b * sum(d.values()) / average))
    return scores


class FAQ:
    """Answer search for the running assistant."""

    def __init__(self, folder: str | Path, config_path: str | Path, policies: dict, device: str | None = None) -> None:
        self.passages, _ = load_faq(config_path, policies)
        self.encoder = load_encoder(Path(folder), device=device)
        self.threshold = json.loads((Path(folder) / "meta.json").read_text(encoding="utf-8"))["threshold"]
        with torch.inference_mode():
            self.vectors = torch.stack(  # [styles, passages, D]
                [self.encoder([p.answers[s] for p in self.passages], "passage") for s in ("en", "bn", "banglish")]
            )

    @torch.inference_mode()
    def search(self, question: str) -> tuple[Passage, float]:
        scores = (self.vectors @ self.encoder([question])[0]).amax(0)
        best = int(scores.argmax())
        return self.passages[best], float(scores[best])

    def answer(self, question: str, language: str) -> str | None:
        passage, score = self.search(question)
        if score < self.threshold:
            return None
        return passage.answers["bn" if language in ("bn", "mixed") else language if language == "banglish" else "en"]
