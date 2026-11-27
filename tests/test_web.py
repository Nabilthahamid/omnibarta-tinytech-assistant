"""The limits that apply when the page is shared through a public link."""

from fastapi.testclient import TestClient

from omnibarta.text.model import Understanding
from omnibarta.web.app import create_app
from omnibarta.web.auth import Accounts
from omnibarta.chat.engine import Engine
from omnibarta.web.protect import BodyLimit, Public
from tests.test_assistant import shop  # noqa: F401  (a fixture)

HOST = "demo-words.trycloudflare.com"


class Greets:
    def __call__(self, text):
        return Understanding("greet", 0.99)


def client(config, shop, **limits):  # noqa: F811
    per_minute = limits.pop("per_minute", 30)
    app = create_app(Engine(config, shop, Greets()), Accounts(), per_minute, Public(HOST, **limits))
    return TestClient(app, base_url=f"http://{HOST}")


def say(web, visitor="1.1.1.1", origin=f"https://{HOST}"):
    return web.post("/api/chat", data={"session_id": "public-session-1", "text": "hello"},
                    headers={"cf-connecting-ip": visitor, "origin": origin})


def test_public_host_and_origin(config, shop):  # noqa: F811
    web = client(config, shop)
    assert say(web).status_code == 200
    assert say(web, origin="https://evil.test").status_code == 403
    assert say(web, origin=f"http://{HOST}").status_code == 403
    assert web.get("/", headers={"host": "evil.test"}).status_code == 400
    assert web.get("/").headers["x-frame-options"] == "DENY"


def test_each_visitor_and_everyone_together_are_limited(config, shop):  # noqa: F811
    web = client(config, shop, per_minute=2, all_messages_per_minute=4)
    assert [say(web, "1.1.1.1").status_code for _ in range(3)] == [200, 200, 429]
    assert say(web, "2.2.2.2").status_code == 200  # another visitor has their own allowance
    assert [say(web, f"3.3.3.{i}").status_code for i in range(2)] == [200, 429]  # the shared limit


def test_account_and_busy_limits(config, shop):  # noqa: F811
    web = client(config, shop, max_accounts=1, max_busy=0)
    account = {"email": "a@example.com", "password": "long enough"}
    assert web.post("/api/register", data=account).status_code == 200
    assert web.post("/api/register", data=account | {"email": "b@example.com"}).status_code == 403
    assert say(web).status_code == 503


def test_local_use_does_not_trust_the_visitor_header(config, shop):  # noqa: F811
    web = TestClient(create_app(Engine(config, shop, Greets()), Accounts(), per_minute=1))
    assert say(web, "1.1.1.1", "http://testserver").status_code == 200
    assert say(web, "9.9.9.9", "http://testserver").status_code == 429


def test_huge_uploads_are_refused(config, shop):  # noqa: F811
    limited = TestClient(BodyLimit(create_app(Engine(config, shop, Greets()), Accounts()), limit=1000))
    big = {"session_id": "public-session-2", "text": "x" * 5000}
    assert limited.post("/api/chat", data=big).status_code == 413

    def pieces():  # no Content-Length header: the bytes are counted as they arrive
        for _ in range(10):
            yield b"x" * 500

    sent = limited.post("/api/chat", content=pieces(), headers={"content-type": "application/x-www-form-urlencoded"})
    assert sent.status_code in (400, 413)
