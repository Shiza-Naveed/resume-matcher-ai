"""Strict Pydantic v2 request/response models for the match endpoint."""
from __future__ import annotations

import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from matcher.api.settings import SETTINGS as S

Skill = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=S.max_skill_chars)]
JobTitle = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=S.max_title_chars)]
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_EXAMPLE_REQUEST = {
    "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI, Git...",
    "candidate_years_exp": 1.5,
    "job_title": "Junior AI Engineer",
    "required_skills": ["python", "fastapi", "sql", "docker"],
    "preferred_skills": ["pytest", "redis"],
}


class MatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, json_schema_extra={"examples": [_EXAMPLE_REQUEST]})

    candidate_resume: str = Field(min_length=1, description=f"Resume text, at most {S.max_text_bytes} bytes (UTF-8).")
    candidate_years_exp: float = Field(ge=0, le=S.max_years_exp, description="Years of professional experience.")
    job_title: JobTitle
    required_skills: list[Skill] = Field(min_length=1, max_length=S.max_skills)
    preferred_skills: list[Skill] = Field(default_factory=list, max_length=S.max_skills)

    @field_validator("candidate_resume")
    @classmethod
    def _sanitize_resume(cls, v: str) -> str:
        if len(v.encode("utf-8")) > S.max_text_bytes:
            raise ValueError(f"candidate_resume exceeds {S.max_text_bytes} bytes")
        v = _CONTROL_CHARS.sub(" ", v)
        if not v.strip():
            raise ValueError("candidate_resume must not be blank")
        return v


class MatchResponse(BaseModel):
    score: float = Field(ge=0, le=100)
    matched_required: list[str]
    missing_required: list[str]
    matched_preferred: list[str]
    missing_preferred: list[str]
    breakdown: dict[str, float]
    capped: bool = Field(description="True when the mandatory-skill cap (55.0) lowered the score.")
    model_version: str
    security_flags: list[str] = Field(default_factory=list, description="Prompt-injection flags raised (the offending text was stripped before scoring).")
    warnings: list[str] = Field(default_factory=list, description="e.g. no_recognized_skills")
    latency_ms: float
    request_id: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
