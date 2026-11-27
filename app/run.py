#!/usr/bin/env python
"""Start the TinyTech assistant.

    python app/run.py --open      on this computer: http://127.0.0.1:8765
    python app/run.py --share     also give a temporary public link (Cloudflare quick tunnel)

A public link works only while this window is open and the computer is awake, and it changes at
every start. Anyone who has it can use the assistant. Public accounts and orders are kept apart
from your local ones, in data/shop_public/. Press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import logging
import queue
import re
import socket
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from omnibarta.config import apply_environment, load_config  # noqa: E402

TUNNEL = REPO / ".tools" / "cloudflared" / "cloudflared.exe"
DOWNLOAD = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
_LINK = re.compile(r"https://([a-z0-9-]+\.trycloudflare\.com)")


def open_tunnel(port: int, seconds: float = 90.0) -> tuple[subprocess.Popen, str]:
    """Start the tunnel and return it with the public host name it was given."""
    process = subprocess.Popen(
        [str(TUNNEL), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )  # fmt: skip
    found: queue.Queue[str] = queue.Queue()

    def read() -> None:  # keeps draining the output, so the tunnel never blocks on a full pipe
        for line in process.stdout:
            if (match := _LINK.search(line)) and match.group(1) != "api.trycloudflare.com":
                found.put(match.group(1))
            if " ERR " in line:
                logging.getLogger("tunnel").warning(line.strip())

    threading.Thread(target=read, daemon=True).start()
    try:
        return process, found.get(timeout=seconds)
    except queue.Empty:
        process.terminate()
        raise RuntimeError("Cloudflare did not give a link. Check the internet connection and try again.") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)  # 8000 is often taken (Docker)
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on; 0.0.0.0 is only for use inside a container")
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    parser.add_argument("--no-voice", action="store_true", help="start faster, without the speech model")
    parser.add_argument("--reply-model", action="store_true",
                        help="let the fine-tuned language model reword simple replies (fact checked)")
    parser.add_argument("--share", action="store_true", help="also give a temporary public link")
    parser.add_argument("--keep-link", metavar="HOST",
                        help="restart behind a tunnel that is still running, so the link stays the same")
    args = parser.parse_args(argv)
    share = args.share or bool(args.keep_link)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if share and not TUNNEL.is_file():
        print(f"Cloudflare's tunnel program is missing. Download\n  {DOWNLOAD}\nand save it as\n  {TUNNEL}", file=sys.stderr)
        return 1
    with socket.socket() as probe:  # fail early and clearly if something else uses the port
        probe.settimeout(1.0)
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            print(f"Port {args.port} is in use. Stop the other chatbot window first, or add --port {args.port + 1}", file=sys.stderr)
            return 1
    config = load_config()
    apply_environment(config, offline=True)
    if args.no_voice:
        config = config.model_copy(update={"asr": config.asr.model_copy(update={"enabled": False})})

    import uvicorn

    from omnibarta.chat.engine import Engine
    from app.server import create_app
    from app.auth import Accounts
    from app.protect import Public

    print("Loading models. This takes a moment...", flush=True)
    shop_dir = config.paths.data_root / "shop_public" if share else None
    engine = Engine.load(config, REPO, reply_model=args.reply_model, shop_dir=shop_dir)
    address = f"http://127.0.0.1:{args.port}"
    tunnel = None
    try:
        if share:
            tunnel, host = (None, args.keep_link) if args.keep_link else open_tunnel(args.port)
            app = create_app(engine, Accounts(shop_dir / "accounts.db"), public=Public(host))
            print(f"\nPUBLIC LINK: https://{host}\nOn this computer: {address}\n"
                  "Anyone with the link can use it. Press Ctrl+C to stop sharing.\n", flush=True)  # fmt: skip
        else:
            app = create_app(engine)
            print(f"\nTinyTech assistant is ready: {address}\nFor order questions, create an account on the page.\n"
                  "Press Ctrl+C to stop.\n", flush=True)  # fmt: skip
        if args.open:
            threading.Timer(1.0, webbrowser.open, [address]).start()
        # proxy_headers off: visitor addresses are read only from Cloudflare's own header
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning", proxy_headers=not share)
    finally:
        if tunnel is not None:
            tunnel.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
