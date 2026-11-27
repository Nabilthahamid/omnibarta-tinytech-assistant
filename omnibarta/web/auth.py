"""Email and password accounts, short-lived sign-in tokens and a per-computer request limit.

Passwords are never stored: only a salted scrypt hash is kept. Email addresses are not
verified, so an account proves nothing about who owns an address. Before linking accounts to
real orders, add email verification and password reset, and serve the page over HTTPS.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path

TOKEN_SECONDS = 2 * 60 * 60
PASSWORD_LENGTH = (8, 128)
_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")


class AccountError(ValueError):
    """A sign-up request that cannot be accepted; the message is shown to the customer."""


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)


class Accounts:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, "
                            "salt BLOB NOT NULL, password BLOB NOT NULL)")  # fmt: skip
        self.tokens: dict[str, tuple[str, float]] = {}

    def register(self, email: str, password: str) -> str:
        """Create an account and return its customer id.

        Raises:
            AccountError: the email or password is not acceptable, or the email is taken.
        """
        email = email.strip().lower()
        if len(email) > 254 or not _EMAIL.match(email):
            raise AccountError("Enter a valid email address.")
        shortest, longest = PASSWORD_LENGTH
        if not shortest <= len(password) <= longest:
            raise AccountError(f"The password needs {shortest} to {longest} characters.")
        salt = secrets.token_bytes(16)
        hashed = _hash(password, salt)
        try:
            with self._lock, self.db:
                number = self.db.execute("INSERT INTO users (email, salt, password) VALUES (?, ?, ?)",
                                         (email, salt, hashed)).lastrowid  # fmt: skip
        except sqlite3.IntegrityError:
            raise AccountError("This email already has an account. Sign in instead.") from None
        return f"user-{number}"

    def count(self) -> int:
        with self._lock:
            return self.db.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def check(self, email: str, password: str) -> str | None:
        """The customer id if the password is right, else ``None``."""
        with self._lock:
            row = self.db.execute("SELECT id, salt, password FROM users WHERE email = ?",
                                  (email.strip().lower(),)).fetchone()  # fmt: skip
        if len(password) > PASSWORD_LENGTH[1]:
            return None
        # An unknown email costs the same time as a wrong password.
        number, salt, stored = row or (None, b"0" * 16, b"")
        matches = secrets.compare_digest(_hash(password, salt), stored)
        return f"user-{number}" if row and matches else None

    def start(self, customer: str) -> str:
        token = secrets.token_urlsafe(32)
        self.tokens[token] = (customer, time.monotonic() + TOKEN_SECONDS)
        return token

    def end(self, token: str) -> None:
        self.tokens.pop(token, None)

    def customer(self, token: str | None) -> str:
        """The signed-in customer, or ``guest``."""
        found = self.tokens.get(token or "")
        if not found or found[1] < time.monotonic():
            self.tokens.pop(token or "", None)
            return "guest"
        return found[0]


class RateLimit:
    def __init__(self, calls: int, seconds: float = 60.0, clock=time.monotonic) -> None:
        self.calls, self.seconds, self.clock = calls, seconds, clock
        self.seen: dict[str, deque] = {}

    def allow(self, who: str) -> bool:
        now, times = self.clock(), self.seen.setdefault(who, deque())
        while times and now - times[0] >= self.seconds:
            times.popleft()
        if len(times) >= self.calls:
            return False
        times.append(now)
        return True
