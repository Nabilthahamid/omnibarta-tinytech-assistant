"""Optional speech output. Off unless the user asks for it.

edge-tts sends the text to an online Microsoft service: tell users before enabling it.
"""

from __future__ import annotations

VOICES = {"bn": "bn-BD-NabanitaNeural", "en": "en-US-AriaNeural", "mixed": "bn-BD-NabanitaNeural",
          "banglish": "bn-BD-NabanitaNeural"}  # Banglish should be transliterated first  # fmt: skip


class NoSpeech:
    async def speak(self, text: str, language: str) -> bytes | None:
        return None


class EdgeSpeech:
    def __init__(self, timeout: float = 20.0) -> None:
        self.timeout = timeout

    async def speak(self, text: str, language: str) -> bytes | None:
        """MP3 bytes, or ``None`` on any failure so the text reply is never blocked."""
        import asyncio

        try:
            import edge_tts

            async def collect() -> bytes:
                stream = edge_tts.Communicate(text, VOICES[language]).stream()
                return b"".join([c["data"] async for c in stream if c["type"] == "audio"])

            return await asyncio.wait_for(collect(), self.timeout)
        except Exception:
            return None
