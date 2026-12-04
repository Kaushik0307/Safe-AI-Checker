"""Run the review workspace alongside the existing checker API."""
from pathlib import Path

import anyio
from fastapi import Request
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app import create_app
from document_reader import FORMATS, MAX_UPLOAD_BYTES, DocumentError, ExtractedDocument, extract_document
from safeguards import error, read_body

app = create_app()
document_capacity = anyio.CapacityLimiter(1)


@app.post("/api/documents/extract", response_model=ExtractedDocument)
async def extract_reference(request: Request, extension: str):
    extension = extension.lower()
    if extension not in FORMATS:
        raise error(415, "unsupported_format", "Choose a PDF, Word, PowerPoint, Excel, text, HTML, or supported image file.")

    try:
        document_capacity.acquire_nowait()
    except anyio.WouldBlock:
        raise error(503, "import_busy", "A document is already being imported. Try again shortly.") from None
    try:
        data = await read_body(
            request, media_type="application/octet-stream", max_bytes=MAX_UPLOAD_BYTES,
            too_large=error(413, "file_too_large", "The file exceeds the 12 MiB upload limit."),
        )
        try:
            return await run_in_threadpool(extract_document, extension, bytes(data))
        except DocumentError as document_error:
            raise error(422, "document_unreadable", str(document_error)) from None
        except ImportError:
            raise error(503, "parser_setup_required", "Install requirements-documents.txt and restart the workspace.") from None
        except Exception:
            raise error(422, "document_unreadable", "The file could not be read. Check the file format and remove any password protection.") from None
    finally:
        document_capacity.release()


app.mount("/review", StaticFiles(directory=Path(__file__).with_name("frontend"), html=True), name="review")
