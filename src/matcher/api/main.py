"""Explainable matching microservice.

Run:   PYTHONPATH=src uvicorn matcher.api.main:app --reload
Docs:  http://127.0.0.1:8000/docs
The normalizer and hybrid matcher are loaded ONCE at startup (lifespan), never per request.
"""
from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from matcher.api.limits import BodyLimitMiddleware
from matcher.api.schemas import HealthResponse, MatchRequest, MatchResponse
from matcher.api.settings import SETTINGS
from matcher.ranking.evaluate import DEFAULT_GOLDEN_DIR, job_spec, load_golden
from matcher.mode import get_mode
from matcher.ranking.hybrid_matcher import HybridMatcher, JobSpec, RankingConfig
from matcher.safety.guardrails import sanitize_resume
from matcher.taxonomy.normalizer import SkillNormalizer

log = logging.getLogger("matcher.api")
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def build_matcher(mode: str = "hybrid") -> HybridMatcher:
    """Load taxonomy + config and fit TF-IDF once, on tuning (dev) data only.
    deterministic_only skips the TF-IDF layer entirely (emergency rollback)."""
    if mode == "deterministic_only":
        return HybridMatcher(config=RankingConfig.load().deterministic(), normalizer=SkillNormalizer())
    matcher = HybridMatcher(normalizer=SkillNormalizer())
    try:
        g = load_golden(DEFAULT_GOLDEN_DIR)
        matcher.fit([p["resume_text"] for p in g["dev"]] + [job_spec(j).text for j in g["jobs"].values()])
    except FileNotFoundError:
        log.warning("golden set not found; falling back to per-request TF-IDF fit")
    return matcher


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.mode = get_mode()
    app.state.matcher = build_matcher(app.state.mode)
    log.info("model loaded: %s (mode=%s)", app.state.matcher.config.model_version, app.state.mode)
    yield
    app.state.matcher = None


app = FastAPI(
    title="Resume-to-Job Matching API",
    version="1.0.0",
    description="Explainable hybrid matcher: skill coverage + TF-IDF similarity + experience, "
                "with a mandatory-skill cap. Returns matched/missing skills and a score breakdown.",
    lifespan=lifespan,
)


app.add_middleware(BodyLimitMiddleware, max_bytes=SETTINGS.max_body_bytes)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id", "")
    rid = rid if _SAFE_REQUEST_ID.match(rid) else f"req_{uuid.uuid4().hex[:6]}"
    request.state.request_id = rid
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    return response


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """422 without echoing the offending input: FastAPI's default body repeats the submitted value,
    which would send a candidate's CNIC/email straight back (and into any gateway log)."""
    errors = []
    for e in exc.errors():
        loc = list(e["loc"])
        if e["type"] == "extra_forbidden":  # the key NAME is client-supplied text too: do not reflect it
            loc[-1] = "<unexpected field>"
        errors.append({"type": e["type"], "loc": loc, "msg": e["msg"]})
    return JSONResponse({"detail": errors}, status_code=422)


@app.get("/healthz", response_model=HealthResponse, tags=["ops"], summary="Liveness and model version")
def healthz(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", model_version=request.app.state.matcher.config.model_version)


@app.post(
    "/api/v1/match",
    response_model=MatchResponse,
    tags=["matching"],
    summary="Score one candidate against one job, with an explanation",
    responses={413: {"description": "Request body too large"},
               422: {"description": "Validation error (bad types, >100 skills, >50KB resume, unknown fields)"}},
)
def match(payload: MatchRequest, request: Request) -> MatchResponse:
    # Sync endpoint: FastAPI runs it in a worker thread, so CPU-bound scoring never blocks the event loop.
    start = time.perf_counter()
    matcher: HybridMatcher = request.app.state.matcher
    job = JobSpec(
        title=payload.job_title,
        description=(f"Required skills: {', '.join(payload.required_skills)}. "
                     f"Preferred skills: {', '.join(payload.preferred_skills)}."),
        required_skills=payload.required_skills,
        preferred_skills=payload.preferred_skills,
        min_years=SETTINGS.infer_min_years(payload.job_title),
    )
    clean = sanitize_resume(payload.candidate_resume)  # PII redaction + injection stripping, BEFORE scoring
    result = matcher.score(clean.text, job, payload.candidate_years_exp)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    skills = [*payload.required_skills, *payload.preferred_skills]
    unknown = sum(1 for s in skills if matcher.normalizer.normalize_skill(s) is None)  # counts only, no skill text
    log.info("request_id=%s score=%.2f latency_ms=%.2f mode=%s skills_total=%d skills_unknown=%d",
             request.state.request_id, result["score"], latency_ms, request.app.state.mode, len(skills), unknown)
    return MatchResponse(
        score=result["score"],
        matched_required=result["matched_required"],
        missing_required=result["missing_required"],
        matched_preferred=result["matched_preferred"],
        missing_preferred=result["missing_preferred"],
        breakdown=result["breakdown"],
        capped=result["capped"],
        model_version=result["model_version"],
        latency_ms=latency_ms,
        security_flags=list(clean.injection_flags),
        warnings=result.get("warnings", []),
        request_id=request.state.request_id,
    )
