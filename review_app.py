"""Run the review workspace alongside the existing checker API."""
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import anyio
from fastapi import Request, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app import Checker, create_app
from document_reader import FORMATS, MAX_UPLOAD_BYTES, DocumentError, ExtractedDocument, OCRRequired, Source, extract_document
from safeguards import error, read_body
from traffic import WorkGate, reserve

work = WorkGate()
checker = Checker()
app = create_app(checker=checker, work=work)
document_capacity = anyio.CapacityLimiter(2)
WORKER_ENVIRONMENT = {"SYSTEMROOT", "WINDIR", "PATH", "PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "TEMP", "TMP", "TMPDIR", "LANG"}


def _extract_with_ocr_worker(extension: str, data: bytes) -> ExtractedDocument:
    env = {key: value for key, value in os.environ.items() if key.upper() in WORKER_ENVIRONMENT}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", PYTHONIOENCODING="utf-8")
    try:
        process = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("document_reader.py")), "--ocr-worker", extension],
            input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
            timeout=65, check=False, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except subprocess.TimeoutExpired:
        raise DocumentError("Image recognition took too long. Try a smaller scan.") from None
    if process.returncode != 0:
        raise DocumentError("Image recognition could not complete. Try a smaller or clearer scan.")
    result = json.loads(process.stdout)
    if result.get("missing_dependency"):
        raise ImportError("The image recognition dependencies are unavailable.")
    if "error" in result:
        raise DocumentError(result["error"])
    return ExtractedDocument(result["text"], [Source(**source) for source in result["sources"]], result["warnings"])


def _extract_reference(extension: str, data: bytes) -> ExtractedDocument:
    if os.getenv("GROUNDCHECK_MODEL_RUNTIME") != "onnx":
        return extract_document(extension, data)
    try:
        return extract_document(extension, data, allow_ocr=False)
    except OCRRequired:
        # The hosted instance cannot keep both native runtimes resident.
        checker.release_models()
        if sys.platform == "linux":
            # glibc can keep released inference buffers mapped until explicitly trimmed.
            trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
            if trim is not None:
                trim(0)
        return _extract_with_ocr_worker(extension, data)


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
                result = await run_in_threadpool(_extract_reference, extension, bytes(data))
            except DocumentError as document_error:
                raise error(422, "document_unreadable", str(document_error)) from None
            except ImportError:
                raise error(503, "parser_setup_required", "Install requirements-documents.txt and restart the workspace.") from None
            except Exception:
                raise error(422, "document_unreadable", "The file could not be read. Check the file format and remove any password protection.") from None
            response.headers["Server-Timing"] = f"queue;dur={queue_ms:.1f}, extract;dur={(perf_counter() - started) * 1000:.1f}"
            return result


app.mount("/review", StaticFiles(directory=Path(__file__).with_name("frontend"), html=True), name="review")
