"""Run the review workspace alongside the existing checker API."""
from pathlib import Path

import anyio
from fastapi import Request
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app import _error, create_app
from document_reader import FORMATS, MAX_UPLOAD_BYTES, DocumentError, ExtractedDocument, extract_document

app = create_app()
document_capacity = anyio.CapacityLimiter(1)


@app.post("/api/documents/extract", response_model=ExtractedDocument)
async def extract_reference(request: Request, extension: str):
    extension = extension.lower()
    if extension not in FORMATS:
        raise _error(415, "unsupported_format", "Choose a PDF, Word, PowerPoint, Excel, text, HTML, or supported image file.")

    try:
        document_capacity.acquire_nowait()
    except anyio.WouldBlock:
        raise _error(503, "import_busy", "A document is already being imported. Try again shortly.") from None
    try:
        data = bytearray()
        async for part in request.stream():
            if len(data) + len(part) > MAX_UPLOAD_BYTES:
                raise _error(413, "file_too_large", "The file exceeds the 12 MiB upload limit.")
            data.extend(part)
        try:
            return await run_in_threadpool(extract_document, extension, bytes(data))
        except DocumentError as error:
            raise _error(422, "document_unreadable", str(error)) from None
        except ImportError:
            raise _error(503, "parser_setup_required", "Install requirements-documents.txt and restart the workspace.") from None
        except Exception:
            raise _error(422, "document_unreadable", "The file could not be read. Check the file format and remove any password protection.") from None
    finally:
        document_capacity.release()


app.mount("/review", StaticFiles(directory=Path(__file__).with_name("frontend"), html=True), name="review")
