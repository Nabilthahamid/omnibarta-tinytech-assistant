"""Upload checks, FFmpeg, and reading photos and sound, including hostile input."""

import asyncio
import io
import struct
import subprocess
import sys
import time
import zlib

import numpy as np
import pytest
import soundfile
from PIL import Image

from omnibarta.media import (
    CorruptMediaError,
    FFmpegError,
    FFmpegTimeoutError,
    FileTooLargeError,
    MediaTooLongError,
    SpoofedMediaError,
    TooManyPixelsError,
    UnsafePathError,
    UnsupportedMediaError,
    audio_command,
    load_image,
    load_waveform,
    run_ffmpeg,
    sniff,
    validate_media,
)


def check(source, kind, tmp_path, config, filename=None):
    return asyncio.run(validate_media(source, kind, tmp_path / "staged", config, filename))


def staged(tmp_path):
    folder = tmp_path / "staged"
    return list(folder.iterdir()) if folder.exists() else []


def test_valid_image_is_staged_under_a_random_name(media, tmp_path, config):
    source = media.image()
    result = check(source, "image", tmp_path, config)
    assert (result.width, result.height, result.format) == (640, 360, "png")
    assert result.path.parent == tmp_path / "staged" and result.path.stem != source.stem
    assert len(result.media_id) == 64


@pytest.mark.parametrize("suffix", [".wav", ".mp3", ".m4a", ".ogg"])
def test_valid_audio_formats(media, tmp_path, config, suffix):
    result = check(media.audio(1.0, suffix), "audio", tmp_path, config)
    assert result.duration_s == pytest.approx(1.0, abs=0.15)


def test_video_and_other_types_are_refused(media, tmp_path, config):
    with pytest.raises(SpoofedMediaError):
        check(media.video(2.0), "audio", tmp_path, config)  # an MP4 that has a video stream
    webm = media.root / "clip.webm"
    media.run("-f", "lavfi", "-i", "testsrc=duration=1:size=160x120:rate=10", "-c:v", "libvpx", str(webm))
    with pytest.raises(UnsupportedMediaError):
        check(webm, "audio", tmp_path, config)
    with pytest.raises(UnsupportedMediaError):
        check(media.audio(1.0, ".flac"), "audio", tmp_path, config)
    assert staged(tmp_path) == []


def test_audio_only_mp4_is_accepted(media, tmp_path, config):
    path = media.root / "only_audio.mp4"
    media.run("-f", "lavfi", "-i", "sine=duration=1", "-c:a", "aac", str(path))
    assert check(path, "audio", tmp_path, config).duration_s == pytest.approx(1.0, abs=0.15)


def test_recording_without_a_duration_header_is_measured(media, tmp_path, config):
    """Recorders that write through a pipe store no duration."""
    data = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=3", "-c:a", "libopus", "-f", "ogg", "pipe:"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    result = check(io.BytesIO(data), "audio", tmp_path, config, filename="rec.ogg")
    assert result.duration_s == pytest.approx(3.0, abs=0.2)


def test_over_long_audio_is_rejected(media, tmp_path, config):
    with pytest.raises(MediaTooLongError):
        check(media.audio(121.5, ".ogg"), "audio", tmp_path, config)


@pytest.mark.parametrize(
    "name,content,kind,error",
    [
        ("fake.mp4", b"this is plain text, not audio" * 10, "audio", UnsupportedMediaError),
        ("script.jpg", b"#!/bin/sh\nrm -rf /\n" * 10, "image", UnsupportedMediaError),
        ("list.mp4", b"#EXTM3U\n#EXTINF:1,\nhttp://127.0.0.1/secret\n", "audio", UnsupportedMediaError),
        ("concat.wav", b"ffconcat version 1.0\nfile /etc/passwd\n", "audio", UnsupportedMediaError),
        ("empty.png", b"", "image", CorruptMediaError),
        ("broken.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 200, "image", CorruptMediaError),
        ("broken.mp4", b"\x00\x00\x00\x18ftypisom" + bytes(range(256)) * 20, "audio", CorruptMediaError),
        ("broken.wav", b"RIFF\x00\x00\x00\x00WAVE" + b"\xff" * 100, "audio", CorruptMediaError),
        ("heic.jpg", b"\x00\x00\x00\x18ftypheic" + b"\x00" * 100, "image", UnsupportedMediaError),
        ("page.html", b"\x89PNG\r\n\x1a\n" + b"\x00" * 100, "image", UnsupportedMediaError),
    ],
)
def test_hostile_and_corrupt_files_give_typed_errors(tmp_path, config, name, content, kind, error):
    source = tmp_path / name
    source.write_bytes(content)
    with pytest.raises(error):
        check(source, kind, tmp_path, config)
    assert staged(tmp_path) == []


def test_spoofed_extension_is_rejected(media, tmp_path, config):
    data = media.image().read_bytes()
    for name, kind in (("photo.jpg", "image"), ("movie.mp4", "audio"), ("sound.wav", "audio")):
        with pytest.raises(SpoofedMediaError):
            check(io.BytesIO(data), kind, tmp_path, config, filename=name)


def test_wrong_upload_slot_is_rejected(media, tmp_path, config):
    with pytest.raises(SpoofedMediaError):
        check(media.audio(1.0), "image", tmp_path, config)
    with pytest.raises(SpoofedMediaError):
        check(media.image(), "audio", tmp_path, config)


def test_size_limit_is_enforced_while_copying(media, tmp_path, config):
    small = config.model_copy(update={"limits": config.limits.model_copy(update={"image_max_bytes": 100})})
    with pytest.raises(FileTooLargeError):
        check(media.image(), "image", tmp_path, small)
    assert staged(tmp_path) == []


def test_pixel_bomb_is_rejected_from_the_header(tmp_path, config):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", 100_000, 100_000, 8, 2, 0, 0, 0)
    bomb = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\x00" * 100)) + chunk(b"IEND", b"")
    with pytest.raises(TooManyPixelsError):
        check(io.BytesIO(bomb), "image", tmp_path, config, filename="bomb.png")
    with pytest.raises(TooManyPixelsError):
        check(media_image_26mp(), "image", tmp_path, config, filename="large.png")


def media_image_26mp() -> io.BytesIO:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("L", (5200, 5000)).save(buffer, "PNG")
    buffer.seek(0)
    return buffer


def test_truncated_image_is_corrupt(media, tmp_path, config):
    data = media.image("grad.png").read_bytes()
    with pytest.raises(CorruptMediaError):
        check(io.BytesIO(data[: len(data) // 2]), "image", tmp_path, config, filename="half.png")


def test_symlinks_and_directories_are_rejected(media, tmp_path, config):
    with pytest.raises(UnsafePathError):
        check(tmp_path, "image", tmp_path, config)
    link = tmp_path / "link.png"
    try:
        link.symlink_to(media.image())
    except OSError:
        pytest.skip("this account cannot create symlinks")
    with pytest.raises(UnsafePathError):
        check(link, "image", tmp_path, config)


def test_hostile_filename_cannot_escape_the_staging_folder(media, tmp_path, config):
    data = io.BytesIO(media.image().read_bytes())
    result = check(data, "image", tmp_path, config, filename="../../evil.png")
    assert result.path.parent == tmp_path / "staged"


def test_sniff_rejects_aac_and_unknown():
    assert sniff(b"\xff\xf1\x50\x80" + b"\x00" * 20) is None
    assert sniff(b"MZ" + b"\x00" * 20) is None
    assert sniff(b"\xff\xfb\x90\x00" + b"\x00" * 20).format == "mp3"


def test_commands_whitelist_protocols_and_force_demuxer(tmp_path, config):
    command = audio_command(tmp_path / "a.mp4", tmp_path / "a.wav", "mov", config.ffmpeg, 5, 16000)
    before_input = command[: command.index("-i")]
    assert before_input[before_input.index("-protocol_whitelist") + 1] == "file,pipe"
    assert before_input[before_input.index("-f") + 1] == "mov"
    assert "-nostdin" in command


def test_timeout_kills_the_process(tmp_path):
    marker = tmp_path / "finished"
    code = f"import time, pathlib; time.sleep(5); pathlib.Path({str(marker)!r}).touch()"
    start = time.perf_counter()
    with pytest.raises(FFmpegTimeoutError):
        asyncio.run(run_ffmpeg([sys.executable, "-c", code], timeout=0.5))
    assert time.perf_counter() - start < 4
    time.sleep(5.5)
    assert not marker.exists()


def test_timeout_kills_real_ffmpeg(config):
    args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-re", "-f", "lavfi", "-i", "testsrc", "-f", "null", "-"]
    with pytest.raises(FFmpegTimeoutError):
        asyncio.run(run_ffmpeg(args, timeout=0.5))


def test_cancellation_kills_the_process(tmp_path):
    marker = tmp_path / "finished"
    code = f"import time, pathlib; time.sleep(3); pathlib.Path({str(marker)!r}).touch()"

    async def scenario():
        task = asyncio.create_task(run_ffmpeg([sys.executable, "-c", code], timeout=30))
        await asyncio.sleep(0.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    time.sleep(3.5)
    assert not marker.exists()


def test_failed_or_missing_executable():
    with pytest.raises(FFmpegError):
        asyncio.run(run_ffmpeg(["ffmpeg", "-nostdin", "-i", "does-not-exist.mp4", "-f", "null", "-"]))
    with pytest.raises(FFmpegError, match="not found"):
        asyncio.run(run_ffmpeg(["omnibarta-no-such-binary"]))


def test_exif_transparency_and_modes(tmp_path):
    image = Image.new("RGB", (40, 20), (10, 20, 30))
    exif = image.getexif()
    exif[0x0112] = 6  # rotate 90 degrees
    image.save(tmp_path / "e.jpg", exif=exif)
    assert load_image(tmp_path / "e.jpg").shape == (40, 20, 3)
    Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(tmp_path / "t.png")
    assert load_image(tmp_path / "t.png").min() == 255  # transparent becomes white
    Image.fromarray(np.full((8, 8), 32768, np.uint16)).save(tmp_path / "d.png")
    assert abs(int(load_image(tmp_path / "d.png")[0, 0, 0]) - 128) <= 1
    Image.new("L", (8, 8), 7).save(tmp_path / "g.png")
    assert load_image(tmp_path / "g.png").shape == (8, 8, 3)


def test_waveform_is_mono_16k(tmp_path):
    stereo = np.random.uniform(-0.5, 0.5, (44100, 2)).astype(np.float32)
    soundfile.write(tmp_path / "s.wav", stereo, 44100)
    wave = load_waveform(tmp_path / "s.wav")
    assert wave.ndim == 1 and wave.dtype == np.float32 and abs(wave.size - 16000) <= 1


def test_empty_and_unreadable_audio(tmp_path):
    soundfile.write(tmp_path / "e.wav", np.zeros(0, np.float32), 16000)
    with pytest.raises(CorruptMediaError):
        load_waveform(tmp_path / "e.wav")
    (tmp_path / "x.wav").write_bytes(b"junk")
    with pytest.raises(CorruptMediaError):
        load_waveform(tmp_path / "x.wav")
