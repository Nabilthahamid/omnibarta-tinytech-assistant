#!/usr/bin/env python
"""Download the models and data the project needs, into this project.

    python scripts/prepare/download.py               all models, training data and speech test clips
    python scripts/prepare/download.py --app         only what the assistant and its training need
    python scripts/prepare/download.py --test-data   public data used ONLY for testing

The public test data is not from TinyTech customers; credit it in the project report:
- Amazon Berkeley Objects (CC BY 4.0): photos of products the shop does not sell.
- CLINC150 / clinc_oos (CC BY 3.0): crowd-written English messages.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import re
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from omnibarta.config import apply_environment, hub_cache_dir, load_config  # noqa: E402

# model id -> the only files to fetch (one set of weights each)
_TEXT_FILES = ["*.json", "*.txt", "*.model"]
APP_MODELS = {
    "xlm-roberta-base": [*_TEXT_FILES, "model.safetensors"],  # MIT
    "intfloat/multilingual-e5-small": [*_TEXT_FILES, "model.safetensors"],  # MIT
    "google/siglip2-base-patch16-224": [*_TEXT_FILES, "model.safetensors"],  # Apache-2.0
}
# for the comparisons, the speech experiment and the optional reply model
EXTRA_MODELS = {
    "openai/whisper-small": [*_TEXT_FILES, "model.safetensors"],  # Apache-2.0
    "Qwen/Qwen2.5-1.5B-Instruct": [*_TEXT_FILES, "model.safetensors"],  # Apache-2.0
    "google/muril-base-cased": [*_TEXT_FILES, "pytorch_model.bin"],  # Apache-2.0
    "csebuetnlp/banglabert": [*_TEXT_FILES, "pytorch_model.bin"],  # CC BY-NC-SA 4.0
}
# dataset id -> (revision, files)
DATASETS = {
    "nafiullah/bangla-ecom-voice-decisions": (None, None),  # non-commercial
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset": (None, None),  # CDLA-Sharing 1.0
    "AmazonScience/massive": ("refs/convert/parquet", ["bn-BD/*"]),  # CC BY 4.0
}
SPEECH_MODEL = "large-v3"  # faster-whisper's copy of Whisper large-v3, used by the assistant
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"  # google/fleurs, CC BY 4.0
SPEECH_URL = "https://www.openslr.org/resources/53/asr_bengali_0.zip"  # OpenSLR 53, CC BY-SA 4.0
ABO = "https://amazon-berkeley-objects.s3.amazonaws.com"
# Product types close to what the shop sells: the hardest photos to reject.
SIMILAR = ("HEADPHONES", "KEYBOARD", "MOUSE", "INPUT_DEVICE", "SPEAKERS", "CHARGING_ADAPTER", "ELECTRONIC", "COMPUTER")
SIMILAR_COUNT, OTHER_COUNT = 150, 150
LISTING_PARTS = "0123"
CLINC_INTENTS = {"greeting": "greet", "thank_you": "thanks", "order_status": "order_status", "oos": "out_of_scope"}


def speech_shard(folder: Path) -> None:
    """Fetch and unpack one part of the OpenSLR 53 Bengali speech corpus (resumable)."""
    folder.mkdir(parents=True, exist_ok=True)
    archive, done = folder / "asr_bengali_0.zip", folder / ".unpacked"
    if done.exists():
        return
    for _ in range(20):
        have = archive.stat().st_size if archive.exists() else 0
        request = urllib.request.Request(SPEECH_URL, headers={"User-Agent": "student-project", "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                total = have + int(response.headers["Content-Length"])
                with open(archive, "ab" if response.status == 206 else "wb") as out:
                    while block := response.read(1 << 20):
                        out.write(block)
            if archive.stat().st_size >= total:
                break
        except urllib.error.HTTPError as error:
            if error.code == 416:  # already complete
                break
            raise
        except OSError as error:
            print("retrying speech download:", error, flush=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(folder)  # zipfile removes absolute and '..' parts from member names
    done.touch()


def fleurs(data_root: Path, cache: Path) -> None:
    """The Bangla and English FLEURS test clips (about 950 MB), used only to measure speech."""
    from huggingface_hub import hf_hub_download

    for group in ("bn_in", "en_us"):
        folder = data_root / "raw" / "fleurs" / group
        clips, done = folder / "test", folder / ".unpacked"
        if done.exists() or any(clips.glob("*.wav")):
            continue
        clips.mkdir(parents=True, exist_ok=True)
        options = {"repo_type": "dataset", "revision": FLEURS_REVISION, "cache_dir": cache}
        (folder / "test.tsv").write_bytes(Path(hf_hub_download("google/fleurs", f"data/{group}/test.tsv", **options)).read_bytes())
        with tarfile.open(hf_hub_download("google/fleurs", f"data/{group}/audio/test.tar.gz", **options)) as bundle:
            for member in bundle:
                name = Path(member.name).name  # only the file name is used, so nothing can land elsewhere
                if member.isfile() and name.lower().endswith(".wav"):
                    (clips / name).write_bytes(bundle.extractfile(member).read())
        done.touch()
        print("ready: FLEURS", group, flush=True)


def models_and_training_data(config, app_only: bool = False) -> None:
    from faster_whisper.utils import download_model
    from huggingface_hub import snapshot_download

    cache = hub_cache_dir(config)
    for model, patterns in (APP_MODELS if app_only else APP_MODELS | EXTRA_MODELS).items():
        # one file at a time: parallel downloads can trip a Windows file-link permission error
        snapshot_download(model, allow_patterns=patterns, cache_dir=cache, max_workers=1)
        print("ready:", model, flush=True)
    download_model(SPEECH_MODEL, cache_dir=str(cache))
    print("ready: Whisper", SPEECH_MODEL, flush=True)
    for name, (revision, patterns) in DATASETS.items():
        snapshot_download(name, repo_type="dataset", revision=revision, allow_patterns=patterns, cache_dir=cache,
                          max_workers=1)  # fmt: skip
        print("ready:", name, flush=True)
    if app_only:
        return
    speech_shard(config.paths.data_root / "raw" / "openslr53")
    print("ready: OpenSLR 53 part 0", flush=True)
    fleurs(config.paths.data_root, cache)


def fetch(url: str, target: Path) -> Path:
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "student-project"})
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read()
        part = target.with_suffix(target.suffix + ".part")
        part.write_bytes(body)
        part.replace(target)
    return target


def amazon_photos(folder: Path, seed: int) -> int:
    raw = folder / "abo"
    with gzip.open(fetch(f"{ABO}/images/metadata/images.csv.gz", raw / "images.csv.gz"), "rt", encoding="utf-8") as handle:
        paths = {row["image_id"]: row["path"] for row in csv.DictReader(handle)}
    similar, other = [], []
    for part in LISTING_PARTS:  # a quarter of the catalog is plenty to sample from
        listing = fetch(f"{ABO}/listings/metadata/listings_{part}.json.gz", raw / f"listings_{part}.json.gz")
        for line in gzip.decompress(listing.read_bytes()).decode("utf-8").splitlines():
            item = json.loads(line)
            image = item.get("main_image_id")
            if image not in paths:
                continue
            kind = (item.get("product_type") or [{"value": "UNKNOWN"}])[0]["value"]
            (similar if any(word in kind for word in SIMILAR) else other).append((image, kind))
    rng = random.Random(seed)
    chosen = [(i, k, "similar") for i, k in rng.sample(sorted(set(similar)), min(SIMILAR_COUNT, len(set(similar))))]
    chosen += [(i, k, "other") for i, k in rng.sample(sorted(set(other)), min(OTHER_COUNT, len(set(other))))]

    def download(entry):
        image, kind, group = entry
        name = f"{image}{Path(paths[image]).suffix.lower()}"
        if not re.fullmatch(r"[\w+-]+\.(jpg|jpeg|png)", name):  # a file name from the internet
            return None
        try:
            fetch(f"{ABO}/images/small/{paths[image]}", folder / "not_in_shop" / name)
        except OSError as error:
            print("skipped", name, error, flush=True)
            return None
        return {"file": name, "group": group, "product_type": kind}

    with ThreadPoolExecutor(8) as pool:
        rows = [row for row in pool.map(download, chosen) if row]
    with (folder / "not_in_shop.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, ["file", "group", "product_type"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def clinc_messages(folder: Path, cache: Path, seed: int) -> int:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("clinc/clinc_oos", "plus/test-00000-of-00001.parquet", repo_type="dataset", cache_dir=cache)
    table = pq.read_table(path)
    names = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["intent"]["names"]
    by_intent: dict[str, list[str]] = {}
    for text, number in zip(table["text"].to_pylist(), table["intent"].to_pylist()):
        if names[number] in CLINC_INTENTS:
            by_intent.setdefault(CLINC_INTENTS[names[number]], []).append(text)
    rng = random.Random(seed)
    rows = [(t, intent) for intent, texts in sorted(by_intent.items()) for t in rng.sample(texts, min(200, len(texts)))]
    with (folder / "messages.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["text", "intent", "language"])
        writer.writerows((t.replace("\t", " "), intent, "en") for t, intent in rows)
    return len(rows)


def test_data(config) -> None:
    folder = config.paths.data_root / "test_public"
    folder.mkdir(parents=True, exist_ok=True)
    print("messages:", clinc_messages(folder, hub_cache_dir(config), config.seed), flush=True)
    print("photos of products not in the shop:", amazon_photos(folder, config.seed), flush=True)
    (folder / "SOURCES.md").write_text(
        "# Public test data (never used for training)\n\n"
        "- Amazon Berkeley Objects, https://amazon-berkeley-objects.s3.amazonaws.com/index.html, CC BY 4.0.\n"
        "- CLINC150 (clinc/clinc_oos), Larson et al. 2019, CC BY 3.0.\n\n"
        "These are not TinyTech customers. Real customer data is still needed (data/collection/).\n", encoding="utf-8")  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--app", action="store_true", help="only what the assistant and its training need")
    choice.add_argument("--test-data", action="store_true", help="download the public test data instead")
    args = parser.parse_args(argv)
    config = load_config()
    apply_environment(config)
    if args.test_data:
        test_data(config)
    else:
        models_and_training_data(config, args.app)
    return 0


if __name__ == "__main__":
    sys.exit(main())
