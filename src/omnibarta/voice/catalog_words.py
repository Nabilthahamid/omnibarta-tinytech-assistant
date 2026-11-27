"""Repair product names that the speech model misspelt.

Only brand names and product-type words from the shop catalog are repaired, by comparing how
words sound ('Phantek' -> 'Fantech'). Every change is reported and the raw transcript is kept.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from rapidfuzz import fuzz

_WORD = re.compile(r"[A-Za-z]{4,}")
# Everyday words that sound like catalog words and must never be changed.
_KEEP = frozenset(
    "have what your price there their please where which with this that show want need take much does about order "
    "house moose mouth keyword board phone charge delivery return policy warranty stock black white color".split()
)
_BANGLA_WORD = re.compile(r"[ঀ-৿]{5,}")
# Shop words customers say; the speech model often changes one sound ('বারেন্টি' for 'ওয়ারেন্টি').
_BANGLA_TERMS = ("ওয়ারেন্টি", "গ্যারান্টি", "ডেলিভারি", "রিটার্ন", "অর্ডার", "ক্যানসেল", "ডিসকাউন্ট", "পেমেন্ট",
                 "কিবোর্ড", "হেডফোন", "গেমপ্যাড")  # fmt: skip


def sound_key(word: str) -> str:
    """A rough pronunciation key: same sound, same letters."""
    w = word.lower()
    for old, new in (("ph", "f"), ("ck", "k"), ("ch", "k"), ("c", "k"), ("q", "k"), ("z", "j"), ("v", "b"), ("y", "i")):
        w = w.replace(old, new)
    w = re.sub(r"(.)\1+", r"\1", w)  # doubled letters
    return w[0] + re.sub(r"[aeiou]+", "a", w[1:])


@dataclass(frozen=True)
class Correction:
    heard: str
    replaced_with: str


class CatalogWords:
    def __init__(self, words: list[str], minimum: float = 88.0) -> None:
        self.words = {w.lower(): w for w in words if len(w) >= 4 and w.isalpha()}
        self.keys = {original: sound_key(original) for original in self.words}
        self.minimum = minimum

    @classmethod
    def from_products(cls, products) -> "CatalogWords":
        brands = [word for p in products for brand in p.brands for word in brand.split()]
        kinds = ["keyboard", "mouse", "gamepad", "headphone", "headset", "keycap", "earbuds", "speaker", "controller"]
        return cls(brands + kinds)

    def correct(self, text: str) -> tuple[str, list[Correction]]:
        changes: list[Correction] = []

        def fix(found: re.Match) -> str:
            word = found.group(0)
            low = word.lower()
            if low in self.words or low in _KEEP or low.rstrip("s") in self.words:
                return word
            key = sound_key(low)
            score, best = max(((fuzz.ratio(key, k), w) for w, k in self.keys.items()), default=(0.0, ""))
            if score < self.minimum or abs(len(best) - len(low)) > 2 or best[0] != key[0] and low[:2] != "ph":
                return word
            changes.append(Correction(word, self.words[best]))
            return self.words[best]

        def fix_bangla(found: re.Match) -> str:
            word = unicodedata.normalize("NFC", found.group(0))
            terms = [unicodedata.normalize("NFC", t) for t in _BANGLA_TERMS]
            if any(word.startswith(t) for t in terms):  # already right, possibly with a suffix
                return found.group(0)
            score, best = max((fuzz.ratio(word, t), t) for t in terms)
            if score < 72.0:
                return found.group(0)
            changes.append(Correction(found.group(0), best))
            return best

        return _BANGLA_WORD.sub(fix_bangla, _WORD.sub(fix, text)), changes
