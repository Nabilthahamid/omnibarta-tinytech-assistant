"""Safety and reply-language checks, and log redaction.

The block list is only a first filter. It will miss most harmful requests, especially in
Bangla and Banglish: measure it on your own red-team set and add a real classifier.
"""

from __future__ import annotations

import re

from omnibarta.language import LanguageDetector

BLOCKED = (r"how (?:do i|to) (?:make|build) a bomb", r"বোমা (?:বানা|তৈরি)", r"bomb (?:banabo|banano|toiri)")
REFUSAL = {"bn": "দুঃখিত, এই অনুরোধে আমি সাহায্য করতে পারব না।", "en": "Sorry, I can't help with that request.",
           "banglish": "Dukkhito, ei request e ami help korte parbo na.",
           "mixed": "দুঃখিত, এই request এ আমি help করতে পারব না।"}  # fmt: skip
_PHONE = re.compile(r"(?:\+?880|\b0)1[3-9]\d{8}\b")
_LONG_ID = re.compile(r"\b\d{10,17}\b")
_SENTENCE = re.compile(r"[^.?!।]*[.?!।]+\s*")


def redact(text: str) -> str:
    """Remove phone numbers and long ID numbers before anything is logged."""
    return _LONG_ID.sub("[id]", _PHONE.sub("[phone]", text))


def is_unsafe(text: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in BLOCKED)


def split_sentences(text: str) -> list[str]:
    """Sentences (ending in . ? ! or the danda) so each can be checked before release."""
    found = _SENTENCE.findall(text)
    rest = text[sum(map(len, found)) :]
    return [s for s in [*found, rest] if s.strip()]


def language_ok(reply: str, expected: str, detector: LanguageDetector) -> bool:
    if len(reply.split()) < 3:
        return True  # too short to judge
    label = detector.detect(reply, expected).label
    return label == expected or expected == "mixed"
