"""Shared fixtures: CPU-only and offline, with small media files made by FFmpeg."""

from __future__ import annotations

import importlib.util
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]
# Tests call "ffmpeg" by name, so put the project's portable copy first when there is one.
_LOCAL_FFMPEG = REPO / ".tools" / "ffmpeg" / "bin"
if _LOCAL_FFMPEG.is_dir():
    os.environ["PATH"] = str(_LOCAL_FFMPEG) + os.pathsep + os.environ.get("PATH", "")

from omnibarta.config import Config, load_config  # noqa: E402


def load_script(name: str):
    """Import a script from scripts/ (or app/run.py) by its file name."""
    [path] = [p for p in (*REPO.glob("scripts/**/*.py"), REPO / "app" / "run.py") if p.stem == name]
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_addoption(parser):
    parser.addoption("--run-integration", action="store_true", help="run tests that load the real speech model")


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: needs downloaded models (use --run-integration)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-integration"):
        return
    skip = pytest.mark.skip(reason="needs --run-integration")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _seed():
    random.seed(42)
    np.random.seed(42)


@pytest.fixture
def config(tmp_path) -> Config:
    """Base config with all writable paths inside the test's temporary directory."""
    base = load_config()
    paths = base.paths.model_copy(update={"data_root": tmp_path / "data", "reports_root": tmp_path / "reports"})
    return base.model_copy(update={"paths": paths})


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args], check=True, timeout=120
    )


class MediaFactory:
    """Creates small synthetic media with ffmpeg's lavfi sources, once per session."""

    def __init__(self, root: Path):
        self.root = root

    def _path(self, name: str) -> Path:
        return self.root / name

    def video(
        self, seconds: float, audio: bool = True, name: str | None = None, size: str = "160x120", rate: int = 10
    ) -> Path:
        path = self._path(name or f"video_{seconds}_{'av' if audio else 'silent'}_{size}.mp4")
        if not path.exists():
            inputs = ["-f", "lavfi", "-i", f"testsrc=duration={seconds}:size={size}:rate={rate}"]
            codecs = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
            if audio:
                inputs += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}:sample_rate=44100"]
                codecs += ["-c:a", "aac", "-shortest"]
            _ffmpeg(*inputs, *codecs, str(path))
        return path

    def audio(self, seconds: float, suffix: str = ".wav", name: str | None = None) -> Path:
        path = self._path(name or f"audio_{seconds}{suffix}")
        if not path.exists():
            _ffmpeg(
                "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}:sample_rate=44100", "-ac", "2", str(path)
            )
        return path

    def image(self, name: str = "image.png", size: tuple[int, int] = (640, 360), color=(200, 30, 30)) -> Path:
        from PIL import Image

        path = self._path(name)
        if not path.exists():
            Image.new("RGB", size, color).save(path)
        return path

    def run(self, *args: str) -> None:
        _ffmpeg(*args)


@pytest.fixture(scope="session")
def media(tmp_path_factory) -> MediaFactory:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    return MediaFactory(tmp_path_factory.mktemp("media"))
