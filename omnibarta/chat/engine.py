"""One customer turn: check the uploads, hear, see, understand, decide and answer."""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from omnibarta.config import Config, hub_cache_dir
from omnibarta.language import LanguageDetector
from omnibarta.language import clean_text
from omnibarta.text.examples import load_intents
from omnibarta.chat.manager import DialogueManager, Session
from omnibarta.chat.tools import Shop
from omnibarta.chat import responder
from omnibarta.media import load_waveform
from omnibarta.media import extract_audio
from omnibarta.media import load_image
from omnibarta.media import validate_media
from omnibarta.chat.guardrails import REFUSAL, is_unsafe, redact
from omnibarta.voice.catalog_words import CatalogWords

logger = logging.getLogger(__name__)
MAX_TEXT = 1000
MAX_SESSIONS = 500


class Unavailable(RuntimeError):
    """A requested feature's model is not loaded."""


@dataclass
class Turn:
    text: str
    products: list[dict]
    language: str
    intent: str
    confidence: float | None = None
    transcript: str | None = None
    handover: bool = False


class Engine:
    def __init__(self, config: Config, shop: Shop, nlu, image_search=None, asr=None, speech=None, faq=None,
                 escalation=None, bangla_asr=None, writer=None) -> None:  # fmt: skip
        self.config, self.shop, self.nlu = config, shop, nlu
        self.image_search, self.asr, self.speech = image_search, asr, speech
        self.bangla_asr, self.writer = bangla_asr, writer  # fine-tuned speech and reply models, optional
        self.detector = LanguageDetector(config.language)
        self.manager = DialogueManager(shop, load_intents()["categories"], faq, escalation)
        self.sessions: dict[str, Session] = {}
        self.languages: dict[str, str] = {}
        self.words = CatalogWords.from_products(shop.products)
        self._gpu = threading.Lock()  # one model call at a time on a single GPU

    @classmethod
    def load(cls, config: Config, root: Path, reply_model: bool = False, shop_dir: Path | None = None) -> "Engine":
        """Load every available model. A missing optional model only switches that feature off."""
        from omnibarta.voice.asr import FasterWhisperASR
        from omnibarta.text.escalation import Escalation
        from omnibarta.text.model import NLU
        from omnibarta.text.faq import FAQ
        from omnibarta.voice.tts import EdgeSpeech
        from omnibarta.vision.search import ImageEncoder
        from omnibarta.vision.search import ImageSearch

        cache = hub_cache_dir(config)
        catalog = config.paths.data_root / "catalog"
        orders = (shop_dir or config.paths.data_root / "shop") / "orders.db"
        shop = Shop(catalog / "catalog.db", catalog / "policies.yaml", orders)
        if not shop.products:
            raise Unavailable("the catalog is empty; run scripts/prepare/get_products.py")
        nlu = NLU(root / "checkpoints" / "nlu", cache_dir=cache)
        image_search = asr = faq = escalation = None
        try:
            faq = FAQ(root / "checkpoints" / "faq", root / "configs" / "faq.yaml", shop.policies)
        except Exception as error:
            logger.warning("answer search is off: %s", error)
        try:
            escalation = Escalation(root / "checkpoints" / "escalation.joblib")
        except Exception as error:
            logger.warning("urgent-case detector is off: %s", error)
        try:
            image_search = ImageSearch(root / "checkpoints" / "vision", ImageEncoder(cache_dir=cache))
        except Exception as error:
            logger.warning("photo search is off: %s", error)
        if config.asr.enabled:
            asr = FasterWhisperASR(config.asr, download_root=cache)
            try:  # load the speech model now, so the first customer does not wait for it
                asr.transcribe(np.zeros(16000, dtype=np.float32))
            except Exception as error:
                logger.warning("voice input is off: %s", error)
                asr = None
        bangla = writer = None
        tuned = root / "checkpoints" / "asr"
        if asr is not None and (tuned / "meta.json").is_file():
            if json.loads((tuned / "meta.json").read_text(encoding="utf-8")).get("use_for_bangla"):
                settings = config.asr.model_copy(update={"model": str(tuned / "ct2"), "language": "bn"})
                bangla = FasterWhisperASR(settings, download_root=cache)
                bangla.transcribe(np.zeros(16000, dtype=np.float32))
        if reply_model:
            from omnibarta.chat.llm import ReplyWriter

            brands = tuple(sorted({b for p in shop.products for b in p.brands if len(b) >= 4}))
            writer = ReplyWriter(root / "checkpoints" / "reply", brands, cache)
        return cls(config, shop, nlu, image_search, asr, EdgeSpeech(), faq, escalation, bangla, writer)

    def session(self, session_id: str, customer: str = "guest") -> Session:
        known = self.sessions.get(session_id)
        if known is None or known.customer != customer:  # signing in or out starts a clean conversation
            if len(self.sessions) >= MAX_SESSIONS:  # forget the oldest conversation
                oldest = next(iter(self.sessions))
                self.sessions.pop(oldest)
                self.languages.pop(oldest, None)
            self.sessions[session_id] = Session(customer=customer)
        return self.sessions[session_id]

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
        self.languages.pop(session_id, None)

    async def _hear(self, data, filename: str | None, language: str | None) -> tuple[str, str | None]:
        if self.asr is None:
            raise Unavailable("voice input is switched off")
        with tempfile.TemporaryDirectory(prefix="omnibarta-voice-") as folder:
            media = await validate_media(data, "audio", Path(folder), self.config, filename)
            target = Path(folder) / f"{uuid.uuid4().hex}.wav"
            await extract_audio(media.path, target, media.demuxer, self.config.ffmpeg,
                                max_seconds=60.0, sample_rate=16000)  # fmt: skip
            wave = await asyncio.to_thread(load_waveform, target, 16000)

        def transcribe():
            with self._gpu:
                wanted = {"bn": "bn", "en": "en", "banglish": "bn"}.get(language or "")
                if wanted == "bn" and self.bangla_asr is not None:
                    return self.bangla_asr.transcribe(wave)
                previous = self.asr.config.language
                self.asr.config.language = wanted
                try:
                    heard = self.asr.transcribe(wave)
                finally:
                    self.asr.config.language = previous
                # automatic mode: the general model detects Bangla, the fine-tuned one writes it down
                if wanted is None and heard.language == "bn" and self.bangla_asr is not None:
                    return self.bangla_asr.transcribe(wave)
                return heard

        result = await asyncio.to_thread(transcribe)
        text, changes = self.words.correct(clean_text(result.text))
        for change in changes:
            logger.info("heard %r, read as %r", change.heard, change.replaced_with)
        return text, result.language

    async def _see(self, data, filename: str | None):
        if self.image_search is None:
            raise Unavailable("photo search is not available")
        with tempfile.TemporaryDirectory(prefix="omnibarta-photo-") as folder:
            media = await validate_media(data, "image", Path(folder), self.config, filename)
            pixels = await asyncio.to_thread(load_image, media.path)

        def search():
            with self._gpu:
                return self.image_search(pixels)

        return await asyncio.to_thread(search)

    async def chat(self, session_id: str, text: str = "", image=None, image_name: str | None = None,
                   audio=None, audio_name: str | None = None, language: str | None = None,
                   customer: str = "guest") -> Turn:  # fmt: skip
        """``image`` and ``audio`` are paths or binary streams.

        Raises:
            MediaError: an upload was rejected.
            Unavailable: the needed model is not loaded.
        """
        session = self.session(session_id, customer)
        text = clean_text(text)[:MAX_TEXT]
        transcript = None
        if audio is not None:
            transcript, _ = await self._hear(audio, audio_name, language)
            if not transcript and not text and image is None:
                lang = language or self.languages.get(session_id, "bn")
                return Turn(responder.say("not_heard", lang), [], lang, "not_heard", transcript="")
            text = f"{text} {transcript}".strip()
        seen = await self._see(image, image_name) if image is not None else None

        previous = self.languages.get(session_id)
        detected = language or (self.detector.detect(text, previous).label if text else previous or "banglish")
        self.languages[session_id] = detected
        logger.info("message from %s: %s", session_id[:8], redact(text)[:200])
        if is_unsafe(text):
            return Turn(REFUSAL[detected], [], detected, "refused", transcript=transcript)

        def understand_and_answer():
            understanding = None
            if text:
                with self._gpu:
                    understanding = self.nlu(text)
            reply = self.manager.handle(session, text, understanding, detected, seen)
            if self.writer is not None and reply.rewrite and text:
                with self._gpu:
                    better = self.writer(text, reply.text, detected, reply.name)
                if better:
                    reply.text = better
            return understanding, reply

        understanding, reply = await asyncio.to_thread(understand_and_answer)
        # the model's confidence belongs to its own intent, not to a suggestion or a shop answer
        unsure = understanding is None or reply.intent in ("recommendation", "faq")
        return Turn(reply.text, reply.products, detected, reply.intent,
                    None if unsure else round(understanding.confidence, 3), transcript, reply.handover)  # fmt: skip
