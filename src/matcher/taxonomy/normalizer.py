"""Skill normalizer: free text -> canonical skills.

Design notes
------------
* The taxonomy lives in ``data/taxonomy.json`` (canonical -> aliases), decoupled from code.
* ``\\b`` is useless for ``C++``, ``C#``, ``.NET`` and ``Node.js`` because ``+ # .`` are
  non-word characters. We use explicit lookarounds instead: an alias must not be glued to
  another token character on either side.
* Very short / common-English aliases (``Go``, ``R``, ``C``, ``ML``, ``Swift``) only match in
  their capitalised form, and not when followed by ``&`` or ``-`` (``R&D``, ``Go-to-market``).
* When two matches overlap (``React Native`` vs ``React``) the longest one wins.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# Token characters that must NOT touch an alias on the left / right.
_TOKEN = r"A-Za-z0-9_+#"
_LEFT = rf"(?<![{_TOKEN}.])"
_RIGHT = rf"(?![{_TOKEN}])(?!\.[A-Za-z0-9])"          # allows a sentence-ending "."
_RIGHT_STRICT = rf"(?![{_TOKEN}&\-])(?!\.[A-Za-z0-9])"  # for ambiguous short aliases

# Aliases that collide with ordinary English words / letters: exact surface forms only.
CASE_SENSITIVE_FORMS: dict[str, tuple[str, ...]] = {
    "go": ("Go", "GO"),
    "r": ("R",),
    "c": ("C",),
    "ml": ("ML",),
    "swift": ("Swift",),
}


@dataclass(frozen=True)
class ExtractionResult:
    canonical_skills: list[str] = field(default_factory=list)
    matched_aliases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, list[str]]:
        return {"canonical_skills": list(self.canonical_skills),
                "matched_aliases": list(self.matched_aliases)}


def _flex_space(alias: str) -> str:
    """Escape an alias, letting any run of whitespace match its spaces."""
    return r"\s+".join(re.escape(part) for part in alias.split())


def load_taxonomy(path: str | Path = DEFAULT_TAXONOMY_PATH) -> dict[str, list[str]]:
    """Load and validate a taxonomy file."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("taxonomy must be a non-empty JSON object")
    owner: dict[str, str] = {}
    for canonical, aliases in raw.items():
        if not isinstance(aliases, list) or not aliases:
            raise ValueError(f"{canonical!r}: aliases must be a non-empty list")
        for alias in aliases:
            key = alias.strip().lower()
            if not key:
                raise ValueError(f"{canonical!r}: empty alias")
            if key in owner and owner[key] != canonical:
                raise ValueError(f"alias {alias!r} maps to both {owner[key]!r} and {canonical!r}")
            owner[key] = canonical
    return raw


class SkillNormalizer:
    """Compile a taxonomy once; call :meth:`extract` many times."""

    def __init__(self, taxonomy: dict[str, list[str]] | None = None) -> None:
        self.taxonomy = taxonomy if taxonomy is not None else load_taxonomy()
        self._alias_to_canonical: dict[str, str] = {}
        self._patterns: list[tuple[re.Pattern[str], str]] = []
        self._cached_extract = lru_cache(maxsize=2048)(self._extract_uncached)
        for canonical, aliases in self.taxonomy.items():
            for alias in aliases:
                key = alias.strip().lower()
                self._alias_to_canonical[key] = canonical
                self._patterns.append((self._compile(key), canonical))

    @staticmethod
    def _compile(alias: str) -> re.Pattern[str]:
        if alias in CASE_SENSITIVE_FORMS:
            forms = "|".join(re.escape(f) for f in CASE_SENSITIVE_FORMS[alias])
            return re.compile(rf"{_LEFT}(?:{forms}){_RIGHT_STRICT}")
        return re.compile(rf"{_LEFT}{_flex_space(alias)}{_RIGHT}", re.IGNORECASE)

    def normalize_skill(self, raw: str) -> str | None:
        """Exact lookup for a single skill string (``' Postgres '`` -> ``'postgresql'``)."""
        if not isinstance(raw, str):
            return None
        key = " ".join(unicodedata.normalize("NFKC", raw).strip().lower().split())
        return self._alias_to_canonical.get(key)

    def extract(self, text: str | None) -> ExtractionResult:
        if text is None:
            return ExtractionResult()
        if not isinstance(text, str):
            raise TypeError(f"text must be str or None, got {type(text).__name__}")
        cached = self._cached_extract(text)  # repeated resumes / job texts are common
        return ExtractionResult(list(cached[0]), list(cached[1]))

    def _extract_uncached(self, text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        text = unicodedata.normalize("NFKC", text)
        if not text.strip():
            return (), ()

        hits: list[tuple[int, int, str, str]] = []  # start, end, surface, canonical
        for pattern, canonical in self._patterns:
            for m in pattern.finditer(text):
                hits.append((m.start(), m.end(), m.group(0), canonical))

        # longest match first; drop anything overlapping an accepted match
        hits.sort(key=lambda h: (-(h[1] - h[0]), h[0]))
        taken: list[tuple[int, int]] = []
        accepted: list[tuple[str, str]] = []
        for start, end, surface, canonical in hits:
            if any(start < e and s < end for s, e in taken):
                continue
            taken.append((start, end))
            accepted.append((surface, canonical))

        return (tuple(sorted({c for _, c in accepted})), tuple(sorted({s for s, _ in accepted})))


@lru_cache(maxsize=1)
def get_default_normalizer() -> SkillNormalizer:
    return SkillNormalizer()


def extract_skills(text: str | None) -> dict[str, list[str]]:
    """Return ``{"canonical_skills": [...sorted unique], "matched_aliases": [...raw, sorted unique]}``."""
    return get_default_normalizer().extract(text).to_dict()


def normalize_skill(raw: str) -> str | None:
    return get_default_normalizer().normalize_skill(raw)
