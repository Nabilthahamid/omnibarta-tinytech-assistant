"""Speech transcription with faster-whisper (GPU int8_float16, CPU int8 fallback)."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from omnibarta.config import ASRConfig

logger = logging.getLogger(__name__)

_LIBRARY_ERRORS = ("library", "cublas", "cudnn", ".dll", "cuda driver", "not compiled with cuda")


class ASRError(RuntimeError):
    """Transcription failed on every available device."""


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float


@dataclass
class Transcript:
    text: str
    segments: list[TranscriptSegment] = field(default_factory=list)  # accepted segments only
    language: str | None = None
    language_probability: float = 0.0
    rejected_segments: int = 0
    device: str = "cpu"


def _add_torch_libraries_to_path() -> None:
    """On Windows, CTranslate2 finds the CUDA DLLs that ship inside the torch wheel."""
    if os.name != "nt":
        return
    try:
        import torch
    except ImportError:
        return
    library_dir = str(Path(torch.__file__).parent / "lib")
    if library_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = library_dir + os.pathsep + os.environ.get("PATH", "")


def _cuda_device_count() -> int:
    _add_torch_libraries_to_path()
    import ctranslate2

    return ctranslate2.get_cuda_device_count()


class FasterWhisperASR:
    """Lazy faster-whisper wrapper. The model loads on first use."""

    def __init__(
        self,
        config: ASRConfig | None = None,
        download_root: str | Path | None = None,
        model_factory: Callable[..., Any] | None = None,
        cuda_device_count: Callable[[], int] = _cuda_device_count,
    ) -> None:
        self.config = config or ASRConfig()
        self.download_root = str(download_root) if download_root else None
        self._factory = model_factory
        self._cuda_device_count = cuda_device_count
        self._models: dict[str, Any] = {}
        self._gpu_disabled = False
        self.name = f"faster-whisper:{self.config.model}"

    def _device(self) -> str:
        if self.config.device == "cpu" or self._gpu_disabled:
            return "cpu"
        if self.config.device == "cuda":
            return "cuda"
        return "cuda" if self._cuda_device_count() > 0 else "cpu"

    def _model(self, device: str) -> Any:
        if device not in self._models:
            factory = self._factory
            if factory is None:
                _add_torch_libraries_to_path()
                from faster_whisper import WhisperModel

                factory = WhisperModel
            compute = self.config.gpu_compute_type if device == "cuda" else self.config.cpu_compute_type
            logger.info("loading %s on %s (%s)", self.config.model, device, compute)
            self._models[device] = factory(
                self.config.model, device=device, compute_type=compute, download_root=self.download_root
            )
        return self._models[device]

    def _decode(self, waveform: np.ndarray, device: str, language: str | None):
        return self._model(device).transcribe(
            waveform,
            language=language,
            beam_size=self.config.beam_size,
            vad_filter=self.config.vad_filter,
            multilingual=self.config.multilingual,
            condition_on_previous_text=False,  # limits repetition loops on noisy audio
        )

    def _run(self, waveform: np.ndarray, device: str) -> Transcript:
        segments, info = self._decode(waveform, device, self.config.language)
        language, probability = info.language, info.language_probability
        sure = self.config.auto_english_min
        if self.config.language is None and sure is not None:
            # Customers speak Bangla or English. Whisper often takes short Bangla speech for another
            # language, but rarely mistakes English. Text is decoded only when read, so this is cheap.
            wanted = "en" if language == "en" and probability >= sure else "bn"
            if wanted != language:
                logger.info("detected %s (%.2f): reading it as %s", language, probability, wanted)
                probability = dict(getattr(info, "all_language_probs", None) or []).get(wanted, 0.0)
                language = wanted
                segments, info = self._decode(waveform, device, wanted)
        accepted: list[TranscriptSegment] = []
        rejected = 0
        for segment in segments:  # a generator: inference errors surface here
            text = segment.text.strip()
            if (
                not text
                or segment.avg_logprob < self.config.min_avg_logprob
                or segment.no_speech_prob > self.config.max_no_speech_prob
            ):
                rejected += 1
                continue
            accepted.append(
                TranscriptSegment(
                    segment.start, segment.end, text, segment.avg_logprob, segment.no_speech_prob
                )
            )
        return Transcript(
            text=" ".join(s.text for s in accepted),
            segments=accepted,
            language=language if accepted else None,
            language_probability=float(probability) if accepted else 0.0,
            rejected_segments=rejected,
            device=device,
        )

    def transcribe(self, waveform: np.ndarray) -> Transcript:
        """Transcribe mono float32 16 kHz audio, falling back to CPU if the GPU fails.

        Raises:
            ValueError: the waveform is not a non-empty 1-D array.
            ASRError: transcription failed on the CPU as well.
        """
        if waveform.ndim != 1 or waveform.size == 0:
            raise ValueError(f"expected non-empty mono audio, got shape {waveform.shape}")
        waveform = waveform.astype(np.float32, copy=False)
        device = self._device()
        if device == "cuda":
            try:
                return self._run(waveform, "cuda")
            except Exception as error:  # CTranslate2 raises plain RuntimeError/ValueError
                logger.warning("GPU transcription failed, using CPU: %s", error)
                # A missing CUDA library will not fix itself; out-of-memory may.
                if any(marker in str(error).lower() for marker in _LIBRARY_ERRORS):
                    self._gpu_disabled = True
                    self._models.pop("cuda", None)
        try:
            return self._run(waveform, "cpu")
        except Exception as error:
            raise ASRError(f"transcription failed: {error}") from error
