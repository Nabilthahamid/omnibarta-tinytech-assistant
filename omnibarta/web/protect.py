"""Limits that protect this computer, above all when the page is shared through a public link."""

from __future__ import annotations

from dataclasses import dataclass

MAX_BODY = 40 * 1024 * 1024  # the largest upload the app accepts is 25 MB


@dataclass(frozen=True)
class Public:
    """Settings for a temporary public link. Without them the server is for this computer only."""

    host: str  # the public host name, e.g. 'words.trycloudflare.com'
    all_messages_per_minute: int = 120  # from everybody together
    all_sign_ins_per_minute: int = 40
    max_accounts: int = 200
    max_busy: int = 6  # chats being answered or waiting at the same time


class _TooLarge(Exception):
    pass


class BodyLimit:
    """Refuse a request body above ``limit`` bytes, whatever its headers claim."""

    def __init__(self, app, limit: int = MAX_BODY) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.limit:
            return await self._refuse(send)
        read, started = 0, False

        async def counted():
            nonlocal read
            message = await receive()
            read += len(message.get("body", b""))
            if read > self.limit:
                raise _TooLarge
            return message

        async def watched(message):
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, counted, watched)
        except _TooLarge:
            if not started:
                await self._refuse(send)

    @staticmethod
    async def _refuse(send):
        body = b'{"detail":"the upload is too large"}'
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})  # fmt: skip
        await send({"type": "http.response.body", "body": body})
