#!/usr/bin/env python
"""Make a fresh copy of the project ready to run: download, collect products and train.

    docker compose up -d mlflow       training is recorded here
    python scripts/setup.py           then: python app/run.py --open

It downloads about 7 GB of models and data into data/ and .hf/, reads the products and photos
from the shop website, and trains the four models the assistant needs. The first run takes a
while; running it again skips what is already downloaded and trains again.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from omnibarta.config import load_config  # noqa: E402
from omnibarta.tracking import check_server  # noqa: E402

SHOP = "https://tinytechbd.com"


def steps(no_mlflow: bool) -> list[list[str]]:
    track = ["--no-mlflow"] if no_mlflow else []
    return [
        ["scripts/prepare/download.py", "--app"],
        ["scripts/prepare/get_products.py", "--url", SHOP],
        ["scripts/train/text_model.py", *track],
        ["scripts/train/urgent_detector.py", *track],
        ["scripts/train/faq_search.py", *track],
        ["scripts/train/photo_search.py", *track],
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-mlflow", action="store_true", help="train without recording the runs")
    args = parser.parse_args(argv)
    config = load_config()
    if not args.no_mlflow:
        check_server()  # fail now, not after the downloads
    sheets = config.paths.data_root / "collection"
    for blank in (REPO / "docs" / "collection").glob("*.csv"):
        if not (sheets / blank.name).exists():  # never overwrite filled sheets
            sheets.mkdir(parents=True, exist_ok=True)
            shutil.copy2(blank, sheets / blank.name)
    for number, step in enumerate(plan := steps(args.no_mlflow), start=1):
        print(f"\n=== step {number} of {len(plan)}: {' '.join(step)}", flush=True)
        if subprocess.run([sys.executable, str(REPO / step[0]), *step[1:]], cwd=REPO).returncode != 0:
            print(f"\nStep {number} failed. Fix the problem above and run setup again.", file=sys.stderr)
            return 1
    print("\nReady. Start the assistant with:  python app/run.py --open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
