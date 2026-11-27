"""Bangla, English, Banglish and mixed text: detecting the language and cleaning text.

``normalize_bn`` and ``normalize_en`` are for scoring (they drop punctuation). ``clean_text`` is for
text that goes to the model (it keeps punctuation). Whisper's ``BasicTextNormalizer`` is deliberately
not used for Bangla: it strips the combining marks that spell the vowels.

The share of Bengali script decides ``bn`` and ``mixed``. Latin-script text is told apart as English
or Banglish by two word lists.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from omnibarta.config import LanguageConfig

Language = Literal["bn", "en", "banglish", "mixed"]

ZWNJ = "‌"
ZWJ = "‍"
_BENGALI = re.compile(r"[ঀ-৿]")
_SPACES = re.compile(r"\s+")
_APOSTROPHES = re.compile(r"(?<=\w)['’ʼ](?=\w)")

# Chat-control syntax that must never reach the tokenizer from user text.
_CONTROL = re.compile(
    r"<\|[^<>|\n]{0,64}\|>"
    r"|</?(?:start_of_turn|end_of_turn|bos|eos|pad|s|im_start|im_end|think|tool_call|tool_response|audio)>"
    r"|\[/?INST\]|<</?SYS>>",
    re.IGNORECASE,
)

_BANGLISH_WORDS = frozenset(
    """ami tumi apni amra tomra apnara amar tomar apnar amader tomader amake tomake apnake
    ki kisu kichu kemon kemne kivabe kibhabe keno kothay kokhon kobe koto kon
    achen acho achi asen nai nei hoy hobe hoyeche hoise hocche hosse hoilo
    kori koro koren korbo korbe korben korte korchi korsi korlam kore
    bhalo valo kharap onek ektu ekta duita shob sob theke jonno shathe sathe
    dhonnobad bujhi bujhte bujhlam parbo parben parbe pari paren
    jabo jabe jaben jacchi geche gese asbe asche ashbe eshechi
    bolo bolen bolun dao daw diben dibo lagbe lage chobi dekhao dekhte dekhen
    eita oita eigula ekhane okhane akhon ekhon tahole kintu abar tai
    bangla bangali nam ki-na naki vai bhai apu
    dam taka takar koto koy ache achhe ase paoa pabo paben pawa jay jabe jai khoroch moddhe modhe vitore bhitore niche
    baire dekhan dekhaw janan bolbo khujchi khujtesi kinte kinbo lagbe lagche nibo niben ferot batil cancel-koren nosto
    kaj korche korse hocche hoyeche pathaben pathano pathaisen kobe kalke aj din masher bochor etar eitar eta eita ota
    konta kon kono shob onno amar amake apnar apnader dorkar sathe kotha chai chay den diben deya hobe hoy somporke
    bistarito assalamu alaikum walaikum salam bhaiya kemon valo bhalo khub baje ekta duita ektu shudhu ar ba theke porbe lage""".split()
)
_ENGLISH_WORDS = frozenset(
    """the a an is are was were be been am and or but of to in on at for with by from about
    this that these those it its i you he she we they my your our their me him her us them
    what which who when where why how can could would should will shall may might must
    do does did have has had not no yes please thank thanks hello
    show tell give make find explain describe summarize translate image video audio file""".split()
)
_TOKEN = re.compile(r"[a-z]+(?:-[a-z]+)?")


@lru_cache(maxsize=1)
def _bangla_normalizer():
    from bnunicodenormalizer import Normalizer

    return Normalizer()


@lru_cache(maxsize=100_000)
def _normalize_bangla_word(word: str) -> str:
    """Canonicalise one Bangla word, keeping the input when the library rejects it.

    The input is also kept if normalising would delete a ZWJ or ZWNJ.
    """
    result = _bangla_normalizer()(word)
    normalised = result.get("normalized") if result else None
    if not normalised:
        return word
    if any(normalised.count(joiner) < word.count(joiner) for joiner in (ZWNJ, ZWJ)):
        return word
    return normalised


def _strip_punctuation(text: str) -> str:
    """Replace punctuation, symbols and control characters with spaces.

    Letters (L), combining marks (M), numbers (N) and the two joiners are kept.
    The danda (U+0964) and double danda (U+0965) are punctuation and are removed.
    """
    kept: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if category[0] in "LMN" or char in (ZWNJ, ZWJ):
            kept.append(char)
        elif category == "Cf":
            continue  # BOM, soft hyphen and other invisible formatting characters
        else:
            kept.append(" ")
    return "".join(kept)


def _collapse(text: str) -> str:
    return _SPACES.sub(" ", text).strip()


def normalize_bn(text: str) -> str:
    """Normalise Bangla text for scoring: NFC, per-word canonical form, no punctuation."""
    words = _strip_punctuation(unicodedata.normalize("NFC", text)).split()
    words = [_normalize_bangla_word(w) if _BENGALI.search(w) else w for w in words]
    return unicodedata.normalize("NFC", " ".join(words))


def normalize_en(text: str) -> str:
    """Normalise English text for scoring: NFKC, lower case, no punctuation."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _APOSTROPHES.sub("", text)
    return _collapse(_strip_punctuation(text))


def normalize_mixed(text: str) -> str:
    """Normalise code-switched text: Bangla words by Bangla rules, the rest by English rules."""
    words = _strip_punctuation(_APOSTROPHES.sub("", unicodedata.normalize("NFC", text))).split()
    return " ".join(
        _normalize_bangla_word(w) if _BENGALI.search(w) else w.lower() for w in words
    )


def sanitize_untrusted(text: str) -> str:
    """Remove chat-control tokens, repeating until none can be re-assembled from fragments."""
    previous = None
    while previous != text:
        previous = text
        text = _CONTROL.sub(" ", text)
    return text


def clean_text(text: str) -> str:
    """Prepare text for the model: NFC, no control characters or chat tokens, tidy spacing.

    Line breaks are preserved; punctuation is preserved.
    """
    text = unicodedata.normalize("NFC", text)
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cs"))
    text = sanitize_untrusted(text)
    lines = (re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


@dataclass(frozen=True)
class LanguageGuess:
    label: Language
    confidence: float
    method: str  # script | heuristic | fallback


def bengali_ratio(text: str) -> float | None:
    """Share of letters and combining marks that are Bengali; ``None`` if there are no letters."""
    bengali = total = 0
    for char in unicodedata.normalize("NFC", text):
        if unicodedata.category(char)[0] not in "LM":
            continue
        total += 1
        if "ঀ" <= char <= "৿":
            bengali += 1
    return bengali / total if total else None


def _heuristic(text: str) -> tuple[Language, float]:
    tokens = _TOKEN.findall(text.lower())
    banglish = sum(t in _BANGLISH_WORDS for t in tokens)
    english = sum(t in _ENGLISH_WORDS for t in tokens)
    if banglish == english == 0:
        return "en", 0.0
    label: Language = "banglish" if banglish >= english else "en"
    # Laplace-smoothed share of the winning list among all list hits.
    return label, (max(banglish, english) + 0.5) / (banglish + english + 1.0)


class LanguageDetector:
    def __init__(self, config: LanguageConfig | None = None) -> None:
        self.config = config or LanguageConfig()

    def detect(self, text: str, previous: Language | None = None) -> LanguageGuess:
        """Classify ``text``; ``previous`` is the conversation's last language."""
        ratio = bengali_ratio(text or "")
        if ratio is None:
            return LanguageGuess(previous or self.config.default, 0.0, "fallback")
        if ratio >= self.config.bn_ratio:
            return LanguageGuess("bn", ratio, "script")
        if ratio >= self.config.mixed_ratio:
            return LanguageGuess("mixed", 1.0, "script")

        label, confidence = _heuristic(text)
        # A low-confidence Latin input inherits a conversation language that uses Latin script.
        if confidence < self.config.min_confidence and previous in ("en", "banglish", "mixed"):
            return LanguageGuess(previous, confidence, "fallback")
        return LanguageGuess(label, confidence, "heuristic")
