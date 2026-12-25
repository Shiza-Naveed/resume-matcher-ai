"""Operating mode switch: MATCHER_MODE=hybrid (default) | deterministic_only (emergency rollback).

deterministic_only turns OFF every learned / generative layer (TF-IDF similarity and any LLM narration)
and keeps taxonomy-based skill matching online. Unknown values fail SAFE to deterministic_only.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("matcher.mode")
MODES = ("hybrid", "deterministic_only")


def get_mode(value: str | None = None) -> str:
    raw = os.environ.get("MATCHER_MODE") if value is None else value
    if raw is None or not raw.strip():
        return "hybrid"
    mode = raw.strip().lower()
    if mode in MODES:
        return mode
    log.warning("unknown MATCHER_MODE %r: failing safe to deterministic_only", raw)
    return "deterministic_only"
