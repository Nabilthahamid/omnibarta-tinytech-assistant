#!/usr/bin/env python
"""Ask the assistant one thing from the command line (inference without the web page).

    python scripts/predict.py "Switch lagbe"
    python scripts/predict.py --photo path/to/product.jpg
    python scripts/predict.py --audio path/to/question.wav
    python scripts/predict.py "amar order kothay" --customer demo     (a sample customer with orders)

Needs the trained models (python scripts/setup.py). Orders are kept in memory and not saved.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from omnibarta.config import apply_environment, load_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="?", default="", help="a message in Bangla, English or Banglish")
    parser.add_argument("--photo", type=Path, help="a product photo (JPG, PNG or WEBP)")
    parser.add_argument("--audio", type=Path, help="a recording (WAV, MP3, OGG or M4A)")
    parser.add_argument("--customer", default="guest", help="use 'demo' for the sample customer's orders")
    args = parser.parse_args(argv)
    if not (args.text or args.photo or args.audio):
        parser.error("give a message, --photo or --audio")
    for path in (args.photo, args.audio):
        if path and not path.is_file():
            parser.error(f"file not found: {path}")
    sys.stdout.reconfigure(encoding="utf-8")
    config = load_config()
    apply_environment(config, offline=True)
    if not args.audio:  # the speech model is large; load it only for a recording
        config = config.model_copy(update={"asr": config.asr.model_copy(update={"enabled": False})})

    from omnibarta.chat.engine import Engine
    from omnibarta.chat.tools import Shop

    engine = Engine.load(config, REPO)
    catalog = config.paths.data_root / "catalog"
    engine.shop = engine.manager.shop = Shop(catalog / "catalog.db", REPO / "configs" / "policies.yaml")
    turn = asyncio.run(engine.chat(
        "command-line", args.text, customer=args.customer,
        image=args.photo, image_name=args.photo.name if args.photo else None,
        audio=args.audio, audio_name=args.audio.name if args.audio else None,
    ))  # fmt: skip
    answer = {"intent": turn.intent, "confidence": turn.confidence, "language": turn.language,
              "heard": turn.transcript, "reply": turn.text,
              "products": [{k: p[k] for k in ("id", "name") if k in p} for p in turn.products]}  # fmt: skip
    print(json.dumps(answer, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
