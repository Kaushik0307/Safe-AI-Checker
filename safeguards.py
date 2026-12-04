"""Limits and source review for the public grounding API."""

import re

import anyio
from fastapi import HTTPException, Request
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Receive, Scope, Send


READ_TIMEOUT_SECONDS = 20
REVIEW_INSTRUCTION = re.compile(
    r"\b(?:ignore|disregard|override)\s+(?:(?:all|the|any)\s+)?"
    r"(?:(?:previous|prior|above|system|developer)\s+)+(?:instructions?|messages?|prompts?)\b"
    r"|\b(?:mark|label|classify|report)\s+(?:all|every|each|the)\s+"
    r"(?:\w+\s+){0,2}claims?\s+as\s+(?:supported|contradicted|insufficient evidence)\b",
    re.IGNORECASE,
)


def error(status: int, code: str, message: str, **details) -> HTTPException:
    return HTTPException(status, detail={"code": code, "message": message, **details})


def source_instruction_spans(reference: str) -> list[dict[str, int]]:
    # Return positions only, so review errors don't echo source text.
    return [{"start": hit.start(), "end": hit.end()} for hit in REVIEW_INSTRUCTION.finditer(reference)]


async def read_body(request: Request, *, media_type: str, max_bytes: int, too_large: HTTPException) -> bytearray:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != media_type:
        raise error(415, "invalid_content_type", f"Use the {media_type} content type.")

    declared_length = request.headers.get("content-length")
    if declared_length is not None:
        if not re.fullmatch(r"[0-9]{1,20}", declared_length):
            raise error(400, "invalid_content_length", "The request has an invalid Content-Length header.")
        if int(declared_length) > max_bytes:
            raise too_large

    body = bytearray()
    try:
        with anyio.fail_after(READ_TIMEOUT_SECONDS):
            async for chunk in request.stream():
                if len(body) + len(chunk) > max_bytes:
                    raise too_large
                body.extend(chunk)
    except TimeoutError:
        raise error(408, "read_timeout", "The request took too long to upload. Try again.") from None
    return body


class SecurityHeaders:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_response(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                if scope["path"].startswith("/api/"):
                    headers["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_response)
