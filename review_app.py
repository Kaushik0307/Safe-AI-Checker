"""Run the review workspace alongside the existing checker API."""
from pathlib import Path
from time import perf_counter

import anyio
from fastapi import Request, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app import create_app
from document_reader import FORMATS, MAX_UPLOAD_BYTES, DocumentError, ExtractedDocument, extract_document
from safeguards import error, read_body
from traffic import WorkGate, reserve

work = WorkGate()
app = create_app(work=work)
document_capacity = anyio.CapacityLimiter(2)


@app.post("/api/documents/extract", response_model=ExtractedDocument)
async def extract_reference(request: Request, response: Response, extension: str):
    extension = extension.lower()
    if extension not in FORMATS:
        raise error(415, "unsupported_format", "Choose a PDF, Word, PowerPoint, Excel, text, HTML, or supported image file.")

    async with reserve(document_capacity):
        data = await read_body(
            request, media_type="application/octet-stream", max_bytes=MAX_UPLOAD_BYTES,
            too_large=error(413, "file_too_large", "The file exceeds the 12 MiB upload limit."),
        )
        async with work.slot() as queue_ms:
            started = perf_counter()
            try:
                result = await run_in_threadpool(extract_document, extension, bytes(data))
            except DocumentError as document_error:
                raise error(422, "document_unreadable", str(document_error)) from None
            except ImportError:
                raise error(503, "parser_setup_required", "Install requirements-documents.txt and restart the workspace.") from None
            except Exception:
                raise error(422, "document_unreadable", "The file could not be read. Check the file format and remove any password protection.") from None
            response.headers["Server-Timing"] = f"queue;dur={queue_ms:.1f}, extract;dur={(perf_counter() - started) * 1000:.1f}"
            return result


app.mount("/review", StaticFiles(directory=Path(__file__).with_name("frontend"), html=True), name="review")
