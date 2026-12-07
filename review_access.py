"""Time-limited access to extended reviews without storing user accounts."""

import hashlib
import hmac
import re
import secrets
from time import time


SESSION_SECONDS = 30 * 60
CODE = re.compile(r"[A-Za-z0-9_-]{24,128}")
TOKEN = re.compile(r"v1\.([0-9]{10,11})\.([a-f0-9]{24})\.([a-f0-9]{64})")


class ReviewAccess:
    def __init__(self, code: str):
        self.key = hashlib.sha256(code.encode()).digest() if CODE.fullmatch(code) else None

    def authenticate(self, code: str) -> str | None:
        if self.key is None or not hmac.compare_digest(self.key, hashlib.sha256(code.encode()).digest()):
            return None
        payload = f"v1.{int(time()) + SESSION_SECONDS}.{secrets.token_hex(12)}"
        return f"{payload}.{self._sign(payload)}"

    def authorized(self, header: str) -> bool:
        if self.key is None or not header.startswith("Bearer "):
            return False
        credential = header.removeprefix("Bearer ")
        match = TOKEN.fullmatch(credential)
        if match is None or int(match[1]) <= int(time()):
            return False
        return hmac.compare_digest(match[3], self._sign(credential.rsplit(".", 1)[0]))

    def _sign(self, payload: str) -> str:
        return hmac.new(self.key, b"groundcheck-extended:" + payload.encode(), "sha256").hexdigest()
