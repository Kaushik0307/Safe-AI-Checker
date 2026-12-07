"""Local JSON API for the Policy Grounding Checker."""

from collections import Counter
import gc
import os
from time import perf_counter
from typing import Literal

import anyio
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from starlette.concurrency import run_in_threadpool

from model_runtime import CpuModels, ModelSetupError
from review_access import ReviewAccess
from resume_grounding import check_resume
from safeguards import SecurityHeaders, error, read_body, source_instruction_spans
from semantic_grounding import (
    MAX_CLAIMS, VERDICTS, ClaimResult, CompoundResult, SemanticEngine, TextLimitError,
    Verdict, check_baseline, split_claims,
)
from tabular_grounding import check_issue_register
from traffic import WorkGate, reserve


Mode = Literal["auto", "semantic", "baseline"]
MAX_REQUEST_BYTES = 220 * 1024
MAX_EXTENDED_REQUEST_BYTES = 1024 * 1024
PUBLIC_REFERENCE_LIMIT = 12_000
EXTENDED_REFERENCE_LIMIT = 80_000
SETUP_MESSAGE = "Install requirements-semantic.txt, run setup_models.py, and restart the API."
EXAMPLE = {
    "reference": (
        "A receipt is required for every return. "
        "Customers may return unopened items within 30 days."
    ),
    "answer": (
        "You must provide a receipt whenever you return an item. "
        "You can return unopened items within 60 days. "
        "Return shipping is free."
    ),
}


class CheckInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    reference: str = Field(min_length=1, max_length=EXTENDED_REFERENCE_LIMIT)
    answer: str = Field(min_length=1, max_length=4_000)
    mode: Mode = "auto"

    @field_validator("reference", "answer")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Provide non-blank text.")
        return value


class CheckOutput(BaseModel):
    mode: Literal["semantic", "baseline", "table", "resume"]
    notice: str | None = None
    grounding: Literal["supported", "partial", "contradicted", "unverified"]
    answer_verdict: Verdict
    summary: dict[str, int]
    claims: list[ClaimResult]


class SessionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    code: str = Field(min_length=1, max_length=128)


async def _read_input(request: Request, extended: bool) -> CheckInput:
    body_limit = MAX_EXTENDED_REQUEST_BYTES if extended else MAX_REQUEST_BYTES
    body = await read_body(
        request, media_type="application/json", max_bytes=body_limit,
        too_large=error(413, "request_too_large", f"The JSON request exceeds {body_limit // 1024:,} KiB."),
    )
    try:
        data = CheckInput.model_validate_json(body)
    except ValidationError as validation_error:
        details = []
        for item in validation_error.errors(include_input=False, include_context=False, include_url=False):
            field = item["loc"][0] if item["loc"] else None
            if field in {"reference", "answer"}:
                limit = CheckInput.model_fields[field].metadata[-1].max_length
                details.append(f"{field} must be non-blank text of at most {limit:,} characters.")
            elif field == "mode":
                details.append("mode must be auto, semantic, or baseline.")
            else:
                details.append("Send valid JSON with reference, answer, and an optional mode.")
        raise error(422, "invalid_input", " ".join(dict.fromkeys(details))) from None
    if not extended and len(data.reference) > PUBLIC_REFERENCE_LIMIT:
        raise error(403, "extended_review_required", "Unlock extended review to check more than 12,000 reference characters.")
    return data


class Checker:
    def __init__(self, load_models=None):
        if load_models is None and os.getenv("GROUNDCHECK_MODEL_RUNTIME") == "onnx":
            from hosted_models import HostedModels

            load_models = HostedModels
        self._load_models = load_models or CpuModels
        self._engine = None
        self.semantic_status = "not_loaded"

    def _semantic_engine(self):
        if self.semantic_status == "unavailable":
            raise ModelSetupError(SETUP_MESSAGE)
        if self._engine is None:
            self.semantic_status = "loading"
            try:
                self._engine = SemanticEngine(self._load_models())
            except ModelSetupError:
                self.semantic_status = "unavailable"
                raise
            self.semantic_status = "ready"
        return self._engine

    def release_models(self):
        if self._engine is not None:
            self._engine = None
            self.semantic_status = "not_loaded"
            gc.collect()

    def check(self, payload: CheckInput, *, extended: bool = False) -> CheckOutput:
        engine = None
        notice = None
        extracted_results = {}
        if payload.mode != "baseline":
            spans = split_claims(payload.answer)
            if len(spans) > MAX_CLAIMS:
                raise TextLimitError(f"Use at most {MAX_CLAIMS} answer claims.")
            extracted_results = check_issue_register(payload.reference, payload.answer)
            extracted_mode = "table"
            if not extracted_results:
                extracted_results = check_resume(payload.reference, payload.answer, spans)
                extracted_mode = "resume"
            if extracted_results and len(extracted_results) == len(spans):
                return self._output(extracted_mode, list(extracted_results.values()))
            try:
                engine = self._semantic_engine()
            except ModelSetupError:
                if payload.mode == "semantic":
                    raise
                notice = "Semantic mode is unavailable. " + SETUP_MESSAGE

        if engine is None:
            mode = "baseline"
            claims = check_baseline(payload.reference, payload.answer, extended=extended)
        else:
            mode = "semantic"
            claims = engine.check(payload.reference, payload.answer, extended=extended)
            if extended and len(payload.reference) > PUBLIC_REFERENCE_LIMIT:
                notice = "Extended review ranked the reference passages by meaning and keywords. The model checked the most relevant passages for each claim."
        if extracted_results:
            # The exact-match fallback can keep multiple clauses in one span.
            # Preserve the independent claims when structured evidence resolved any of them.
            if engine is None:
                results = {}
                for span in spans:
                    matched = check_baseline(payload.reference, span.text, extended=extended)
                    if matched:
                        item = matched[0]
                        results[span.start] = ClaimResult(span, item.verdict, item.explanation, item.evidence, item.candidates)
            else:
                results = {claim.claim.start: claim for claim in claims}
            results.update(extracted_results)
            claims = [results[start] for start in sorted(results)]
        return self._output(mode, claims, notice)

    @staticmethod
    def _output(mode, claims, notice=None):
        claims = [part for claim in claims for part in (claim.parts if isinstance(claim, CompoundResult) else (claim,))]
        if len(claims) > MAX_CLAIMS:
            raise TextLimitError(f"Use at most {MAX_CLAIMS} answer claims.")
        counts = Counter(claim.verdict for claim in claims)
        if counts["Contradicted"]:
            grounding = "contradicted"
        elif claims and counts["Supported"] == len(claims):
            grounding = "supported"
        elif counts["Supported"] or any(
            claim.evidence and all(
                entry.assessment in {"entailment", "education evidence", "skills evidence", "work evidence"}
                for entry in claim.evidence
            )
            for claim in claims
        ):
            grounding = "partial"
        else:
            grounding = "unverified"
        answer_verdict = {"supported": "Supported", "contradicted": "Contradicted"}.get(grounding, "Insufficient evidence")
        return CheckOutput(
            mode=mode, notice=notice, grounding=grounding, answer_verdict=answer_verdict,
            summary={verdict: counts[verdict] for verdict in VERDICTS},
            claims=claims,
        )


def create_app(checker: Checker | None = None, work: WorkGate | None = None) -> FastAPI:
    api = FastAPI(title="Policy Grounding Checker", version="1.0.0")
    origins = [origin.strip().rstrip("/") for origin in os.getenv("GROUNDCHECK_WEB_ORIGINS", "").split(",") if origin.strip()]
    if origins:
        api.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "Authorization"],
            expose_headers=["Retry-After", "Server-Timing"],
        )
    api.add_middleware(SecurityHeaders)
    service = checker or Checker()
    work = work or WorkGate()
    input_capacity = anyio.CapacityLimiter(12)
    session_capacity = anyio.CapacityLimiter(2)
    access = ReviewAccess(os.getenv("GROUNDCHECK_LONG_REVIEW_CODE", ""))
    demo_results: dict[Mode, CheckOutput] = {}

    @api.get("/")
    async def index():
        return {"service": api.title, "docs": "/docs", "check": "/api/check"}

    @api.get("/healthz")
    async def health():
        return {"status": "ok", "semantic": service.semantic_status}

    @api.get("/api/example")
    async def example():
        return EXAMPLE

    @api.post("/api/session")
    async def create_session(request: Request):
        if access.key is None:
            raise error(503, "extended_review_unavailable", "Extended review is unavailable on this server.")
        async with reserve(session_capacity):
            body = await read_body(
                request, media_type="application/json", max_bytes=1024,
                too_large=error(413, "request_too_large", "The access request is too large."),
            )
        try:
            credential = access.authenticate(SessionInput.model_validate_json(body).code)
        except ValidationError:
            credential = None
        if credential is None:
            raise error(401, "invalid_access_code", "The extended-review access code is invalid.")
        return {"token": credential, "reference_limit": EXTENDED_REFERENCE_LIMIT}

    @api.post(
        "/api/check",
        response_model=CheckOutput,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"application/json": {"schema": CheckInput.model_json_schema()}},
            },
        },
    )
    async def check(request: Request, response: Response):
        authorization = request.headers.get("Authorization", "")
        extended = access.authorized(authorization)
        if authorization and not extended:
            raise error(401, "invalid_session", "Your extended-review session is invalid or has expired.")
        async with reserve(input_capacity):
            payload = await _read_input(request, extended)
        spans = source_instruction_spans(payload.reference)
        if spans:
            raise error(
                422, "review_source_instructions",
                "Review the highlighted source text before checking. It appears to tell the checker what verdict to give or which instructions to ignore.",
                spans=spans,
            )
        public_demo = payload.reference == EXAMPLE["reference"] and payload.answer == EXAMPLE["answer"]
        if public_demo and (result := demo_results.get(payload.mode)) is not None:
            response.headers["Server-Timing"] = 'demo_cache;desc="hit"'
            return result

        async with work.slot() as queue_ms:
            if public_demo and (result := demo_results.get(payload.mode)) is not None:
                response.headers["Server-Timing"] = f'queue;dur={queue_ms:.1f}, demo_cache;desc="hit"'
                return result
            started = perf_counter()
            try:
                result = await run_in_threadpool(service.check, payload, extended=extended)
            except ModelSetupError:
                raise error(503, "model_setup_required", SETUP_MESSAGE) from None
            except TextLimitError as limit_error:
                raise error(422, "text_limit", str(limit_error)) from None
            except Exception:
                # Exception details may include policy or answer text.
                raise error(500, "check_failed", "The checker could not complete this request.") from None
            response.headers["Server-Timing"] = f"queue;dur={queue_ms:.1f}, check;dur={(perf_counter() - started) * 1000:.1f}"
            if public_demo and result.notice is None:
                demo_results[payload.mode] = result
            return result

    return api


app = create_app()
