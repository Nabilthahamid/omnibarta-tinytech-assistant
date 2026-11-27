"""Scores (Bangla-safe ROUGE-L, word and character errors) and the saved result files."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import regex

from omnibarta.language import normalize_bn, normalize_en, normalize_mixed

NORMALIZERS = {"bn": normalize_bn, "en": normalize_en, "banglish": normalize_en, "mixed": normalize_mixed}
# Letters, combining marks (Bangla vowel signs), digits and joiners form words.
_WORD = regex.compile(r"[\p{L}\p{M}\p{N}‌‍]+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _lcs(a: list[str], b: list[str]) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        diagonal = 0
        for j, y in enumerate(b, start=1):
            diagonal, row[j] = row[j], diagonal + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


def rouge_l(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Mean longest-common-subsequence F1. Common ROUGE packages drop all Bangla by default."""
    scores = []
    for prediction, reference in zip(predictions, references):
        p, r = tokenize(prediction), tokenize(reference)
        common = _lcs(p, r)
        scores.append(0.0 if common == 0 else 2 * common / (len(p) + len(r)))
    return float(np.mean(scores)) if scores else 0.0


def error_rates(predictions: Sequence[str], references: Sequence[str], language: str = "mixed") -> dict:
    import jiwer

    normalise = NORMALIZERS[language]
    pairs = [(normalise(r), normalise(p)) for p, r in zip(predictions, references)]
    pairs = [(r, p) for r, p in pairs if r]
    if not pairs:
        return {"n": 0, "wer": None, "cer": None}
    refs, hyps = [r for r, _ in pairs], [p for _, p in pairs]
    return {"n": len(pairs), "wer": float(jiwer.wer(refs, hyps)), "cer": float(jiwer.cer(refs, hyps))}


def save_metrics(reports: Path, name: str, values: dict) -> Path:
    """One JSON file of measured numbers per part, read by the final report and by MLflow."""
    path = Path(reports) / "metrics" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_metrics(reports: Path) -> dict[str, dict]:
    folder = Path(reports) / "metrics"
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))}
