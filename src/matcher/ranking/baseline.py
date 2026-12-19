"""Baseline: pure keyword overlap (no taxonomy, no weighting, no explanations)."""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_TOKEN = re.compile(r"[a-z0-9+#.]+")


def tokens(text: str) -> set[str]:
    toks = (t.strip(".") for t in _TOKEN.findall((text or "").lower()))
    return {t for t in toks if t and t not in ENGLISH_STOP_WORDS}


def keyword_overlap_score(resume_text: str, job_text: str) -> float:
    """Fraction of the job's keywords that also appear in the resume, in [0, 1]."""
    job = tokens(job_text)
    return len(job & tokens(resume_text)) / len(job) if job else 0.0
