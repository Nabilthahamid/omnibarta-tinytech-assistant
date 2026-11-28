"""Typed settings loaded from configs/base.yaml and checked by pydantic."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "base.yaml"


def local_tool(name: str, root: Path) -> str:
    """Prefer the portable copy in ``<root>/.tools/ffmpeg/bin`` for a bare program name.

    An explicit path in the config is left alone, as is any name without a local copy
    (it is then looked up on ``PATH``).
    """
    if Path(name).name != name:
        return name
    candidate = root / ".tools" / "ffmpeg" / "bin" / (f"{name}.exe" if os.name == "nt" else name)
    return str(candidate) if candidate.is_file() else name


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class PathsConfig(_Strict):
    data_root: Path = Path("data")
    reports_root: Path = Path("reports")
    hf_home: Path = Path(".hf")


class LimitsConfig(_Strict):
    image_max_bytes: int = Field(10 * 1024 * 1024, gt=0)
    image_max_pixels: int = Field(25_000_000, gt=0)
    audio_max_bytes: int = Field(25 * 1024 * 1024, gt=0)
    audio_max_seconds: float = Field(120.0, gt=0)
    duration_tolerance_seconds: float = Field(0.5, ge=0)


class FFmpegConfig(_Strict):
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    timeout_seconds: float = Field(60.0, gt=0)


class ASRConfig(_Strict):
    enabled: bool = True
    model: str = "large-v3"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    gpu_compute_type: str = "int8_float16"
    cpu_compute_type: str = "int8"
    vad_filter: bool = True
    multilingual: bool = False
    language: str | None = None
    # automatic mode: English only if Whisper is at least this sure, else Bangla; None: any language
    auto_english_min: float | None = Field(0.6, ge=0, le=1)
    beam_size: int = Field(5, ge=1)
    min_avg_logprob: float = -1.0
    max_no_speech_prob: float = Field(0.8, ge=0, le=1)


class LanguageConfig(_Strict):
    bn_ratio: float = Field(0.8, ge=0, le=1)
    mixed_ratio: float = Field(0.2, ge=0, le=1)
    min_confidence: float = Field(0.7, ge=0, le=1)
    default: Literal["bn", "en", "banglish", "mixed"] = "bn"


class Config(_Strict):
    seed: int = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    ffmpeg: FFmpegConfig = Field(default_factory=FFmpegConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    language: LanguageConfig = Field(default_factory=LanguageConfig)

    def resolve_paths(self, root: Path) -> "Config":
        """Return a copy whose relative paths are anchored at ``root``."""

        def anchor(path: Path) -> Path:
            return path if path.is_absolute() else (root / path)

        paths = self.paths.model_copy(
            update={name: anchor(getattr(self.paths, name)) for name in PathsConfig.model_fields}
        )
        ffmpeg = self.ffmpeg.model_copy(
            update={
                name: local_tool(getattr(self.ffmpeg, name), root)
                for name in ("ffmpeg_bin", "ffprobe_bin")
            }
        )
        return self.model_copy(update={"paths": paths, "ffmpeg": ffmpeg})


def load_config(path: str | Path | None = None, root: Path | None = None) -> Config:
    """Load and validate a YAML config.

    Args:
        path: YAML file; defaults to ``configs/base.yaml``.
        root: Directory that relative paths are resolved against; defaults to the project folder.

    Raises:
        FileNotFoundError: if the file does not exist.
        pydantic.ValidationError: if a value is invalid or a key is unknown.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return Config.model_validate(raw).resolve_paths(root or REPO_ROOT)


def hub_cache_dir(config: Config) -> Path:
    """Hugging Face model cache: the user's environment if set, else the configured drive."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return config.paths.hf_home / "hub"


def utf8_output() -> None:
    """Print Bangla (and MLflow's symbols) also when Windows sends the output to a file or a pipe."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def apply_environment(config: Config, offline: bool = False) -> None:
    """Point model downloads at the configured drive unless the user already set it.

    ``offline`` is for answering messages: every model is already on disk, and without it some
    libraries still ask Hugging Face while loading, so the app could not start without internet.

    Must run before ``transformers`` or ``huggingface_hub`` are imported.
    """
    utf8_output()
    os.environ.setdefault("HF_HOME", str(config.paths.hf_home))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
