"""Web server: the chat page, one chat endpoint and the product photos.

By default it serves this computer only (127.0.0.1). A temporary public link (run.py --share) adds
shared limits. Orders are samples and emails are not verified, so it is a demonstration only.
"""

import base64
import logging
import re
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from omnibarta.media import MediaError
from omnibarta.web.auth import AccountError, Accounts, RateLimit
from omnibarta.chat.engine import Engine, Unavailable
from omnibarta.web.protect import BodyLimit, Public

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
_SESSION = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def create_app(engine: Engine, accounts: Accounts | None = None, per_minute: int = 30,
               public: Public | None = None) -> FastAPI:  # fmt: skip
    accounts = accounts or Accounts(engine.config.paths.data_root / "shop" / "accounts.db")
    messages, sign_ins = RateLimit(per_minute), RateLimit(10)
    everyone_messages = RateLimit(public.all_messages_per_minute) if public else None
    everyone_sign_ins = RateLimit(public.all_sign_ins_per_minute) if public else None
    busy = 0
    app = FastAPI(title="TinyTech Assistant", docs_url=None, redoc_url=None)
    # Refuse other host names, so a web page elsewhere cannot reach the local server by DNS tricks.
    hosts = ["127.0.0.1", "localhost", "testserver", *([public.host] if public else [])]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)
    photos = (engine.config.paths.data_root / "catalog").resolve()

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        origin, host = request.headers.get("origin"), request.headers.get("host")
        allowed = {f"{request.url.scheme}://{host}"}
        if public and host == public.host:  # the tunnel speaks https outside and http to this server
            allowed = {f"https://{public.host}"}
        if request.method == "POST" and origin and origin not in allowed:
            return JSONResponse({"detail": "requests from other sites are not allowed"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def visitor(request: Request) -> str:
        """Who to count limits for. Behind the tunnel every connection comes from this computer."""
        if public and request.headers.get("host") == public.host:
            return request.headers.get("cf-connecting-ip", "unknown")
        return request.client.host if request.client else "unknown"

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html")

    def limit_sign_ins(request: Request) -> None:
        if not sign_ins.allow(visitor(request)) or (everyone_sign_ins and not everyone_sign_ins.allow("all")):
            raise HTTPException(429, "Too many tries. Wait one minute.")

    def signed_in(customer: str) -> dict:
        return {"token": accounts.start(customer), "orders": engine.shop.order_ids(customer)}

    @app.post("/api/register")
    def register(request: Request, email: str = Form("", max_length=254), password: str = Form("", max_length=128)):
        limit_sign_ins(request)
        if public and accounts.count() >= public.max_accounts:
            raise HTTPException(403, "This demo has reached its limit of accounts.")
        try:
            customer = accounts.register(email, password)
        except AccountError as error:
            raise HTTPException(400, str(error)) from None
        engine.shop.add_sample_orders(customer)
        return signed_in(customer)

    @app.post("/api/login")
    def login(request: Request, email: str = Form("", max_length=254), password: str = Form("", max_length=128)):
        limit_sign_ins(request)
        customer = accounts.check(email, password)
        if customer is None:
            raise HTTPException(401, "Wrong email or password. New here? Press 'Create account'.")
        return signed_in(customer)

    @app.post("/api/logout")
    def logout(token: str = Form("", max_length=128)):
        accounts.end(token)
        return {"ok": True}

    @app.get("/healthz")
    @app.get("/api/health")
    def health():
        return {"status": "ok", "products": len(engine.shop.products),
                "photo_search": engine.image_search is not None, "voice": engine.asr is not None}  # fmt: skip

    @app.get("/photos/{path:path}")
    def photo(path: str):
        target = (photos / path).resolve()
        allowed = target.is_relative_to(photos / "photos") and target.suffix.lower() in (".jpg", ".png", ".webp")
        if not allowed or not target.is_file():
            raise HTTPException(404, "no such photo")
        return FileResponse(target)

    @app.post("/api/reset")
    def reset(session_id: str = Form(...)):
        engine.reset(session_id)
        return {"ok": True}

    @app.post("/api/chat")
    async def chat(
        request: Request, token: str = Form("", max_length=128),
        session_id: str = Form(...), text: str = Form(""), language: str = Form("auto"), speak: bool = Form(False),
        image: UploadFile | None = File(None), audio: UploadFile | None = File(None),
    ):  # fmt: skip
        nonlocal busy
        if not messages.allow(visitor(request)) or (everyone_messages and not everyone_messages.allow("all")):
            raise HTTPException(429, "too many messages; wait a minute")
        if not _SESSION.match(session_id):
            raise HTTPException(422, "bad session id")
        if language not in ("auto", "bn", "en", "banglish"):
            raise HTTPException(422, "unknown language")
        if not (text.strip() or image or audio):
            raise HTTPException(422, "send a message, a photo or a recording")
        if public and busy >= public.max_busy:
            raise HTTPException(503, "The assistant is busy. Please try again in a moment.")
        busy += 1
        try:
            turn = await engine.chat(
                session_id, text,
                image=image.file if image else None, image_name=image.filename if image else None,
                audio=audio.file if audio else None, audio_name=audio.filename if audio else None,
                language=None if language == "auto" else language,
                customer=accounts.customer(token),
            )  # fmt: skip
        except MediaError as error:
            return JSONResponse({"detail": str(error), "code": error.code}, status_code=400)
        except Unavailable as error:
            return JSONResponse({"detail": str(error)}, status_code=503)
        except Exception:
            logger.exception("chat failed")
            return JSONResponse({"detail": "something went wrong on the server"}, status_code=500)
        finally:
            busy -= 1
        body = turn.__dict__ | {"audio": None}
        if speak and engine.speech is not None:
            spoken = turn.text.split("\n•")[0][:600]  # the bullet list of features is not read aloud
            sound = await engine.speech.speak(spoken, "bn" if turn.language in ("bn", "mixed", "banglish") else "en")
            body["audio"] = base64.b64encode(sound).decode() if sound else None
        return body

    app.add_middleware(BodyLimit)  # added last, so it checks a request before anything reads it
    return app
