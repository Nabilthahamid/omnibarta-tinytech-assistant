"""Photo and voice uploads: checking them, converting audio with FFmpeg and reading them.

Uploads are copied into a private folder under a random name while being hashed and size-checked.
The type is decided by the first bytes; client file names are only used to check that the extension
is honest. FFmpeg commands are compiled to argument lists, so no shell is ever involved.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

import ffmpeg
import numpy as np
import soundfile
import torch
import torchaudio
from PIL import Image, ImageOps

from omnibarta.config import Config, FFmpegConfig


class MediaError(Exception):
    """Base class for rejected or unprocessable media. ``code`` is stable and API-safe."""

    code = "media_error"


class UnsupportedMediaError(MediaError):
    code = "unsupported_type"


class SpoofedMediaError(MediaError):
    """The content does not match the file extension or the upload slot."""

    code = "type_mismatch"


class UnsafePathError(MediaError):
    code = "unsafe_path"


class FileTooLargeError(MediaError):
    code = "too_large"


class MediaTooLongError(MediaError):
    code = "too_long"


class TooManyPixelsError(MediaError):
    code = "too_many_pixels"


class CorruptMediaError(MediaError):
    code = "corrupt_media"


class FFmpegError(MediaError):
    code = "ffmpeg_failed"


class FFmpegTimeoutError(FFmpegError):
    code = "ffmpeg_timeout"


# ---------------------------------------------------------------------------- running FFmpeg

PROTOCOL_WHITELIST = "file,pipe"


async def _kill(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    # Drain the pipes so the transport closes and file handles are released.
    await asyncio.shield(process.communicate())


async def run_ffmpeg(args: list[str], timeout: float = 60.0) -> bytes:
    """Run an ffmpeg or ffprobe argument list and return what it printed.

    Args:
        args: Full argument list; ``args[0]`` is the executable.
        timeout: Seconds before the process is killed.

    Raises:
        FFmpegTimeoutError: the process exceeded ``timeout`` and was killed.
        FFmpegError: the executable is missing or returned a non-zero exit code.
    """
    try:
        process = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as error:
        raise FFmpegError(f"executable not found: {args[0]}") from error
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
    except asyncio.TimeoutError as error:
        await _kill(process)
        raise FFmpegTimeoutError(f"{Path(args[0]).name} exceeded {timeout:g} s and was killed") from error
    except asyncio.CancelledError:
        await _kill(process)
        raise
    if process.returncode != 0:
        message = stderr.decode("utf-8", errors="replace").strip()
        raise FFmpegError(f"{Path(args[0]).name} exit {process.returncode}: {message[-1500:]}")
    return stdout


def probe_command(path: Path, demuxer: str, config: FFmpegConfig, *extra: str) -> list[str]:
    """ffprobe command with the demuxer forced to the type found from the first bytes."""
    return [
        config.ffprobe_bin, "-v", "error",
        "-protocol_whitelist", PROTOCOL_WHITELIST,
        "-f", demuxer,
        "-print_format", "json",
        *extra,
        str(path),
    ]  # fmt: skip


def audio_command(
    source: Path, target: Path, demuxer: str, config: FFmpegConfig, max_seconds: float, sample_rate: int
) -> list[str]:
    """First audio stream -> mono 16-bit PCM WAV, decoding at most ``max_seconds``."""
    stream = ffmpeg.input(str(source), protocol_whitelist=PROTOCOL_WHITELIST, f=demuxer)
    output = ffmpeg.output(
        stream["a:0"], str(target),
        ac=1, ar=sample_rate, acodec="pcm_s16le", t=f"{max_seconds:.3f}", f="wav",
    )  # fmt: skip
    return output.global_args("-nostdin", "-hide_banner", "-loglevel", "error").overwrite_output().compile(
        cmd=config.ffmpeg_bin)  # fmt: skip


async def extract_audio(
    source: Path, target: Path, demuxer: str, config: FFmpegConfig, max_seconds: float, sample_rate: int = 16000
) -> Path:
    """Write the audio track of ``source`` to ``target`` as 16 kHz mono PCM."""
    command = audio_command(source, target, demuxer, config, max_seconds, sample_rate)
    try:
        await run_ffmpeg(command, config.timeout_seconds)
    except FFmpegTimeoutError:
        raise
    except FFmpegError as error:
        raise CorruptMediaError(f"could not decode audio: {error}") from error
    if not target.is_file():
        raise CorruptMediaError("audio decoding produced no output")
    return target


# ---------------------------------------------------------------------------- checking uploads

Kind = Literal["image", "audio"]
Source = str | Path | BinaryIO
_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class SniffedType:
    format: str
    kind: Kind
    suffix: str
    demuxer: str | None = None  # forced ffmpeg demuxer for audio
    pil_format: str | None = None


_JPEG = SniffedType("jpeg", "image", ".jpg", pil_format="JPEG")
_PNG = SniffedType("png", "image", ".png", pil_format="PNG")
_WEBP = SniffedType("webp", "image", ".webp", pil_format="WEBP")
_WAV = SniffedType("wav", "audio", ".wav", demuxer="wav")
_MP3 = SniffedType("mp3", "audio", ".mp3", demuxer="mp3")
_OGG = SniffedType("ogg", "audio", ".ogg", demuxer="ogg")
_M4A = SniffedType("m4a", "audio", ".m4a", demuxer="mov")
_MP4 = SniffedType("mp4", "audio", ".mp4", demuxer="mov")  # accepted only when it holds no video

_EXTENSIONS: dict[str, frozenset[str]] = {
    ".jpg": frozenset({"jpeg"}),
    ".jpeg": frozenset({"jpeg"}),
    ".png": frozenset({"png"}),
    ".webp": frozenset({"webp"}),
    ".wav": frozenset({"wav"}),
    ".mp3": frozenset({"mp3"}),
    ".ogg": frozenset({"ogg"}),
    ".oga": frozenset({"ogg"}),
    ".opus": frozenset({"ogg"}),
    ".m4a": frozenset({"m4a", "mp4"}),
    ".mp4": frozenset({"mp4", "m4a"}),
}
_MP4_BRANDS = {b"isom", b"iso2", b"iso4", b"iso5", b"iso6", b"mp41", b"mp42", b"avc1", b"dash", b"M4V ",
               b"MSNV", b"3gp4", b"3gp5", b"3gp6", b"mmp4", b"f4v "}  # fmt: skip


@dataclass
class ValidatedMedia:
    """A staged file that passed every check."""

    media_id: str  # SHA-256 of the bytes
    kind: Kind
    format: str
    path: Path
    size_bytes: int
    demuxer: str | None = None
    duration_s: float | None = None
    width: int | None = None
    height: int | None = None


def sniff(head: bytes) -> SniffedType | None:
    """Identify a file from its first bytes; ``None`` if it is not an accepted type."""
    if head.startswith(b"\xff\xd8\xff"):
        return _JPEG
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return _PNG
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return _WEBP
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return _WAV
    if head[:4] == b"OggS":
        return _OGG
    if head[:3] == b"ID3":
        return _MP3
    # MPEG audio frame sync with layer III bits and a valid bitrate index (excludes AAC ADTS).
    if len(head) >= 3 and head[0] == 0xFF and head[1] & 0xE6 == 0xE2 and head[2] >> 4 != 0x0F:
        return _MP3
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"M4A ", b"M4B "):
            return _M4A
        return _MP4 if brand in _MP4_BRANDS else None  # rejects HEIC, AVIF and unknown brands
    return None


def stage_file(
    source: Source, kind: Kind, dest_dir: Path, config: Config, filename: str | None = None
) -> tuple[Path, str, int, SniffedType]:
    """Copy ``source`` into ``dest_dir`` under a random name, enforcing type and size.

    Returns:
        ``(staged_path, sha256, size_bytes, sniffed_type)``. Nothing is left behind on failure.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_symlink():
            raise UnsafePathError("symbolic links are not accepted")
        if not path.is_file():
            raise UnsafePathError("media source is not a regular file")
        filename = filename or path.name
        with path.open("rb") as handle:
            return stage_file(handle, kind, dest_dir, config, filename)

    extension = Path(filename).suffix.lower() if filename else ""
    if extension and extension not in _EXTENSIONS:
        raise UnsupportedMediaError(f"unsupported file extension: {extension!r}")

    limit = getattr(config.limits, f"{kind}_max_bytes")
    head = source.read(_CHUNK)
    # Short reads are legal for streams; make sure enough bytes are present to sniff.
    while 0 < len(head) < 64 and (more := source.read(_CHUNK)):
        head += more
    if not head:
        raise CorruptMediaError("empty file")
    detected = sniff(head)
    if detected is None:
        raise UnsupportedMediaError("content is not a supported media type")
    if kind != detected.kind:
        raise SpoofedMediaError(f"{detected.format} content cannot be used as {kind}")
    if extension and detected.format not in _EXTENSIONS[extension]:
        raise SpoofedMediaError(f"extension {extension!r} does not match {detected.format} content")

    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / f"{uuid.uuid4().hex}{detected.suffix}"
    digest, size, completed = hashlib.sha256(), 0, False
    try:
        with target.open("xb") as out:
            chunk = head
            while chunk:
                size += len(chunk)
                if size > limit:
                    raise FileTooLargeError(f"{kind} exceeds the {limit} byte limit")
                digest.update(chunk)
                out.write(chunk)
                chunk = source.read(_CHUNK)
        completed = True
    finally:
        if not completed:
            target.unlink(missing_ok=True)
    return target, digest.hexdigest(), size, detected


def _inspect_image(path: Path, detected: SniffedType, config: Config) -> tuple[int, int]:
    """Check dimensions from the header, then decode fully to catch truncation."""
    limit = config.limits.image_max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path, formats=[detected.pil_format]) as image:
                width, height = image.size
                if width * height > limit:
                    raise TooManyPixelsError(f"image has {width * height} pixels; limit is {limit}")
                image.load()
    except Image.DecompressionBombError as error:
        raise TooManyPixelsError("image dimensions are far above the limit") from error
    except (OSError, SyntaxError, ValueError) as error:
        raise CorruptMediaError(f"could not decode image: {type(error).__name__}") from error
    return width, height


def _seconds(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


async def _packet_duration(path: Path, demuxer: str, config: Config) -> float | None:
    """Duration from packet timestamps, for files whose headers omit it (browser recordings)."""
    command = probe_command(
        path, demuxer, config.ffmpeg,
        "-select_streams", "a:0", "-show_entries", "packet=pts_time,duration_time",
    )  # fmt: skip
    printed = await run_ffmpeg(command, config.ffmpeg.timeout_seconds)
    starts, ends = [], []
    for packet in json.loads(printed or b"{}").get("packets", []):
        try:
            start = float(packet["pts_time"])
        except (KeyError, ValueError):
            continue
        starts.append(start)
        ends.append(start + (_seconds(packet.get("duration_time")) or 0.0))
    return _seconds(max(ends) - min(starts)) if starts else None


async def _audio_duration(path: Path, demuxer: str, config: Config) -> float:
    """Check that the file is audio only and within the time limit; return its length."""
    command = probe_command(path, demuxer, config.ffmpeg, "-show_format", "-show_streams")
    try:
        info = json.loads(await run_ffmpeg(command, config.ffmpeg.timeout_seconds))
    except FFmpegTimeoutError:
        raise
    except (FFmpegError, json.JSONDecodeError) as error:
        raise CorruptMediaError(f"ffprobe could not read the file: {error}") from error

    streams = info.get("streams", [])
    if any(s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic") for s in streams):
        raise SpoofedMediaError("a file with a video stream cannot be used as audio")
    audios = [s for s in streams if s.get("codec_type") == "audio"]
    if not audios:
        raise CorruptMediaError("no audio stream found")

    container = _seconds(info.get("format", {}).get("duration"))
    declared = [d for d in [container, *(_seconds(s.get("duration")) for s in streams)] if d]
    duration = _seconds(audios[0].get("duration")) or container
    if duration is None:
        try:
            duration = await _packet_duration(path, demuxer, config)
        except FFmpegTimeoutError:
            raise
        except FFmpegError as error:
            raise CorruptMediaError(f"could not measure duration: {error}") from error
    if duration is None:
        raise CorruptMediaError("media has no measurable duration")

    limit = config.limits.audio_max_seconds
    longest = max([duration, *declared])
    if longest > limit + config.limits.duration_tolerance_seconds:
        raise MediaTooLongError(f"audio lasts {longest:.1f} s; limit is {limit:g} s")
    return min(duration, limit)


async def validate_media(
    source: Source, kind: Kind, dest_dir: Path, config: Config, filename: str | None = None
) -> ValidatedMedia:
    """Stage and fully check one upload.

    Raises:
        MediaError: a typed subclass naming the reason. The staged copy is removed.
    """
    staging = asyncio.ensure_future(asyncio.to_thread(stage_file, source, kind, dest_dir, config, filename))
    try:
        path, media_id, size, detected = await asyncio.shield(staging)
    except asyncio.CancelledError:
        await asyncio.wait([staging])  # let the copy finish so the caller can delete it
        raise
    media = ValidatedMedia(media_id, kind, detected.format, path, size, detected.demuxer)
    valid = False
    try:
        if kind == "image":
            media.width, media.height = await asyncio.to_thread(_inspect_image, path, detected, config)
        else:
            assert detected.demuxer is not None
            media.duration_s = await _audio_duration(path, detected.demuxer, config)
        valid = True
    finally:
        if not valid:
            path.unlink(missing_ok=True)
    return media


# ---------------------------------------------------------------------------- reading

def to_rgb(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation and convert to RGB, placing transparency on white."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    if image.mode.startswith("I;16"):
        # PIL clips 16-bit values when converting; scale to 8 bits first.
        return Image.fromarray((np.asarray(image) >> 8).astype(np.uint8)).convert("RGB")
    return image.convert("RGB")


def load_image(path: str | Path) -> np.ndarray:
    """Read the first frame of an image file as uint8 ``[H, W, 3]`` at native resolution."""
    try:
        with Image.open(path) as image:
            image.load()
            return np.asarray(to_rgb(image), dtype=np.uint8).copy()
    except (OSError, SyntaxError, ValueError) as error:
        raise CorruptMediaError(f"could not decode image: {type(error).__name__}") from error


def load_waveform(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    """Read any soundfile-supported file as mono float32 ``[S]`` at ``sample_rate``.

    Audio is read with soundfile; ``torchaudio.load`` is avoided because from torchaudio 2.9
    it depends on TorchCodec.
    """
    try:
        data, source_rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    except (RuntimeError, soundfile.LibsndfileError) as error:
        raise CorruptMediaError("could not read decoded audio") from error
    if data.shape[0] == 0:
        raise CorruptMediaError("audio contains no samples")
    wave = torch.from_numpy(data.mean(axis=1))
    if source_rate != sample_rate:
        wave = torchaudio.functional.resample(wave, source_rate, sample_rate)
    wave = torch.nan_to_num(wave, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
    return wave.numpy().astype(np.float32)
