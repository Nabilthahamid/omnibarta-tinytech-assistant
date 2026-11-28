"""Speech to text: with a fake model, and (``--run-integration``) with the real one.

The real-model tests also need the FLEURS test clips in ``data/raw/fleurs``.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from omnibarta.config import hub_cache_dir, load_config
from omnibarta.language import bengali_ratio
from omnibarta.media import load_waveform
from omnibarta.voice.asr import ASRError, FasterWhisperASR

WAVE = np.zeros(1600, np.float32)
CONFIG = load_config()
FLEURS = CONFIG.paths.data_root / "raw" / "fleurs"


def segment(text, logprob=-0.3, silence=0.1):
    return SimpleNamespace(start=0.0, end=1.0, text=text, avg_logprob=logprob, no_speech_prob=silence)


def factory(segments, failing_devices=(), message="CUDA out of memory", created=None):
    class Model:
        def __init__(self, name, device, compute_type, download_root):
            self.device, self.compute_type = device, compute_type
            if created is not None:
                created.append((device, compute_type))

        def transcribe(self, wave, **options):
            def generate():
                if self.device in failing_devices:
                    raise RuntimeError(message)
                yield from segments

            return generate(), SimpleNamespace(language="bn", language_probability=0.9)

    return Model


def test_low_confidence_and_silent_segments_are_rejected():
    segments = [segment(" ভালো "), segment("noise", logprob=-1.6), segment("hush", silence=0.95), segment("  ")]
    result = FasterWhisperASR(model_factory=factory(segments), cuda_device_count=lambda: 0).transcribe(WAVE)
    assert result.text == "ভালো" and result.rejected_segments == 3 and result.language == "bn"
    assert result.device == "cpu"


@pytest.mark.parametrize("detected,chance,chosen", [("ml", 0.7, "bn"), ("en", 0.4, "bn"), ("en", 0.9, "en"),
                                                   ("bn", 0.3, "bn")])  # fmt: skip
def test_automatic_mode_reads_bangla_unless_clearly_english(detected, chance, chosen):
    asked = []

    class Model:
        def __init__(self, *args, **options):
            pass

        def transcribe(self, wave, **options):
            asked.append(options["language"])
            heard = options["language"] or detected
            info = SimpleNamespace(language=heard, language_probability=chance, all_language_probs=[(detected, chance)])
            return iter([segment(heard)]), info

    result = FasterWhisperASR(model_factory=Model, cuda_device_count=lambda: 0).transcribe(WAVE)
    assert asked == ([None] if chosen == detected else [None, chosen])  # decoded again only when changed
    assert result.language == chosen and result.text == chosen


def test_a_chosen_language_is_not_second_guessed():
    config = CONFIG.asr.model_copy(update={"language": "hi"})
    result = FasterWhisperASR(config, model_factory=factory([segment("x")]), cuda_device_count=lambda: 0)
    assert result.transcribe(WAVE).text == "x"


def test_nothing_accepted_reports_no_language():
    asr = FasterWhisperASR(model_factory=factory([segment("x", logprob=-9)]), cuda_device_count=lambda: 0)
    result = asr.transcribe(WAVE)
    assert result.text == "" and result.language is None and result.language_probability == 0.0


def test_gpu_uses_int8_float16_and_falls_back_to_cpu():
    created = []
    asr = FasterWhisperASR(
        model_factory=factory([segment("hi")], failing_devices={"cuda"}, created=created),
        cuda_device_count=lambda: 1,
    )
    assert asr.transcribe(WAVE).device == "cpu"
    assert created == [("cuda", "int8_float16"), ("cpu", "int8")]
    asr.transcribe(WAVE)  # an out-of-memory error is transient: the GPU is tried again
    assert not asr._gpu_disabled


def test_missing_cuda_library_disables_the_gpu():
    asr = FasterWhisperASR(
        model_factory=factory(
            [segment("hi")], failing_devices={"cuda"}, message="Library cublas64_12.dll is not found"
        ),
        cuda_device_count=lambda: 1,
    )
    asr.transcribe(WAVE)
    assert asr._gpu_disabled and asr._device() == "cpu"


def test_failure_on_every_device_raises_and_bad_input_is_rejected():
    asr = FasterWhisperASR(
        model_factory=factory([], failing_devices={"cuda", "cpu"}), cuda_device_count=lambda: 1
    )
    with pytest.raises(ASRError):
        asr.transcribe(WAVE)
    with pytest.raises(ValueError):
        asr.transcribe(np.zeros((2, 10), np.float32))


def clip(language: str) -> Path:
    files = sorted((FLEURS / language / "test").glob("*.wav"))
    if not files:
        pytest.skip(f"FLEURS {language} test audio is not extracted")
    return files[0]


@pytest.fixture(scope="module")
def asr():
    return FasterWhisperASR(CONFIG.asr, download_root=hub_cache_dir(CONFIG))


@pytest.mark.integration
@pytest.mark.parametrize("language,code", [("bn_in", "bn"), ("en_us", "en")])
def test_asr_detects_language_and_script(asr, language, code):
    result = asr.transcribe(load_waveform(clip(language)))
    print(code, result.device, round(result.language_probability, 2), result.text)
    assert result.language == code and result.text
    assert (bengali_ratio(result.text) > 0.8) == (code == "bn")


@pytest.mark.integration
def test_asr_gives_nothing_for_silence(asr):
    result = asr.transcribe(np.zeros(5 * 16000, np.float32))
    assert result.text == ""


@pytest.mark.integration
def test_asr_runs_on_the_gpu_when_present(asr):
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    assert asr.transcribe(load_waveform(clip("en_us"))).device == "cuda"
