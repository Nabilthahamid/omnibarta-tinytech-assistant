"""Should a person take over? Transparent rules plus a small trained classifier.

'Urgent' means an angry customer, a money problem, or a safety problem. Plain requests for a
human are handled by the intent model.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

from omnibarta.text.examples import Example

_RULES = {
    "safety": r"smoke|spark|burn(t|ing|ed)?\b|fire\b|electric shock|shock lag|exploded|melt|ধোঁয়া|আগুন|পুড়ে|শক লাগ|"
              r"dhoya|agun|pure ge(se|che)|shock (khai|lage)",
    "money": r"charged twice|double payment|money (was )?(deducted|taken)|paid but|not refunded|fraud|scam|cheat|"
             r"টাকা (কেটে|নিয়ে)|প্রতারণা|ঠকা|দুইবার টাকা|taka (kete|niye|kaite)|thok|protarona|dui ?bar taka",
    "angry": r"worst|useless|pathetic|disgusting|never (buy|order) again|consumer rights|police|legal action|"
             r"বাজে সার্ভিস|ফালতু|জঘন্য|থানায়|মামলা|ভোক্তা অধিকার|faltu|baje service|joghonno|mamla|thana(y| te)",
}  # fmt: skip

# Risky messages by group and language. Split by sentence; the classifier never sees test ones.
_URGENT = {
    "en": ["my keyboard started smoking", "the adapter caught fire", "I got an electric shock from the cable",
           "there is a burning smell from the speaker", "the charger melted on my desk", "you took my money twice",
           "money was deducted but no order was placed", "I paid yesterday and got nothing", "this is a scam",
           "you cheated me", "I want my money back right now", "worst shop I have ever used", "this is completely useless",
           "I will report you to consumer rights", "I am going to take legal action", "nobody answers and I am furious",
           "third time I am asking, this is unacceptable", "you sent a fake product", "I am extremely angry with your service",
           "my payment disappeared"],
    "bn": ["কিবোর্ড থেকে ধোঁয়া বের হচ্ছে", "অ্যাডাপ্টারে আগুন ধরে গেছে", "তার থেকে শক লাগছে", "স্পিকার থেকে পোড়া গন্ধ আসছে",
           "চার্জার গলে গেছে", "আমার টাকা দুইবার কেটে নিয়েছে", "টাকা কেটেছে কিন্তু অর্ডার হয়নি", "টাকা দিয়েও কিছু পাইনি",
           "এটা সরাসরি প্রতারণা", "আপনারা আমাকে ঠকিয়েছেন", "এখনই আমার টাকা ফেরত দিন", "এত জঘন্য দোকান আগে দেখিনি",
           "একদম ফালতু সার্ভিস", "আমি ভোক্তা অধিকারে অভিযোগ করব", "আমি মামলা করব", "কেউ উত্তর দেয় না, খুব রাগ হচ্ছে",
           "তিনবার বললাম, এটা মানা যায় না", "আপনারা নকল পণ্য পাঠিয়েছেন", "আপনাদের উপর ভীষণ বিরক্ত", "আমার পেমেন্ট গায়েব"],
    "banglish": ["keyboard theke dhoya ber hocche", "adapter e agun dhore geche", "cable theke shock lagche",
                 "speaker theke pora gondho ashche", "charger gole geche", "amar taka duibar kete niyeche",
                 "taka kete nise kintu order hoyni", "taka diyeo kichu pai nai", "eta pura protarona",
                 "apnara amake thokaisen", "ekhoni amar taka ferot den", "eto joghonno dokan age dekhi nai",
                 "ekdom faltu service", "ami consumer rights e complain korbo", "ami mamla korbo",
                 "keu reply dey na, khub rag hocche", "tinbar bollam, eta mana jay na", "apnara nokol product pathaisen",
                 "apnader upor onek birokto", "amar payment gayeb"],
}  # fmt: skip


def rules(text: str) -> str | None:
    """The first rule that matches, or ``None``."""
    low = text.lower()
    return next((name for name, pattern in _RULES.items() if re.search(pattern, low)), None)


def examples(ordinary: list[Example], seed: int = 42) -> dict[str, list[tuple[str, int, str]]]:
    """``(text, urgent, language)`` rows split 60/20/20. Ordinary rows come from the intent data."""
    rng = random.Random(seed)
    parts: dict[str, list] = {"train": [], "val": [], "test": []}
    for language, sentences in _URGENT.items():
        rows = sentences[:]
        rng.shuffle(rows)
        n = len(rows)
        for part, chunk in (("train", rows[: int(0.6 * n)]), ("val", rows[int(0.6 * n) : int(0.8 * n)]),
                            ("test", rows[int(0.8 * n) :])):  # fmt: skip
            parts[part] += [(t, 1, language) for t in chunk]
    # Complaints from the intent data are unhappy customers too: more examples for training only.
    upset = [e for e in ordinary if e.intent == "complaint"]
    parts["train"] += [(e.text, 1, e.language) for e in upset]
    calm = [e for e in ordinary if e.intent not in ("complaint", "contact_human")]
    rng.shuffle(calm)
    cut = int(0.6 * len(calm)), int(0.8 * len(calm))
    for part, chunk in zip(parts, (calm[: cut[0]], calm[cut[0] : cut[1]], calm[cut[1] :])):
        parts[part] += [(e.text, 0, e.language) for e in chunk]
    return parts


def train_classifier(rows: list[tuple[str, int, str]], seed: int = 42, strength: float = 4.0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
        ("logreg", LogisticRegression(max_iter=2000, C=strength, class_weight="balanced", random_state=seed)),
    ])  # fmt: skip
    return model.fit([r[0].lower() for r in rows], [r[1] for r in rows])


class Escalation:
    """Rules or classifier, whichever fires: missing an urgent case is worse than a false alarm."""

    def __init__(self, path: str | Path) -> None:
        import joblib

        saved = joblib.load(path)  # joblib files can run code: load only files you created
        self.model, self.threshold = saved["model"], saved["threshold"]

    def __call__(self, text: str) -> str | None:
        if reason := rules(text):
            return reason
        score = float(self.model.predict_proba([text.lower()])[0, 1])
        return "classifier" if score >= self.threshold else None
