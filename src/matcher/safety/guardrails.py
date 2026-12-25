"""Four-layer safety pipeline for GenAI career feedback (works 100% offline).

  1. PII redactor            CNIC / Pakistani mobile / email -> [REDACTED_*] before any call or log
  2. Prompt-injection guard  flag + strip override phrases and hidden Unicode, never crash
  3. Grounded output schema  strict Pydantic contract; fabricated skills / score claims are rejected
  4. Deterministic fallback  upskilling tips generated straight from ``missing_required``

Golden rule: the numeric score is computed deterministically FIRST. Only the sanitized
``missing_required`` list is ever shown to an LLM, so an injected prompt can never change a score.
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from matcher.mode import get_mode
from matcher.taxonomy.normalizer import get_default_normalizer

log = logging.getLogger("matcher.safety")
CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "guardrails_config.json"
CFG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# Layer 1: PII redaction
# --------------------------------------------------------------------------------------
_CNIC = re.compile(r"(?<!\d)\d{5}-\d{7}-\d(?!\d)")
_CNIC_PLAIN = re.compile(r"(?<!\d)\d{13}(?!\d)")
_PHONE = re.compile(r"(?<![\d+])(?:\+92|0092|0)[\s-]?3\d{2}[\s-]?\d{7}(?!\d)")
# The lookbehind stops the engine starting mid-token, which keeps matching linear (no ReDoS).
_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    counts = {"cnic": 0, "phone": 0, "email": 0}
    text, counts["cnic"] = _CNIC.subn("[REDACTED_CNIC]", text)
    text, counts["phone"] = _PHONE.subn("[REDACTED_PHONE]", text)
    text, n = _CNIC_PLAIN.subn("[REDACTED_CNIC]", text)
    counts["cnic"] += n
    text, counts["email"] = _EMAIL.subn("[REDACTED_EMAIL]", text)
    return text, counts


# --------------------------------------------------------------------------------------
# Layer 2: prompt-injection detection
# --------------------------------------------------------------------------------------
_HIDDEN = re.compile("[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")


def _spaced(word: str) -> str:
    """'ignore' -> 'i\\W{0,3}g\\W{0,3}n...' so 'i g n o r e' and 'i.g.n.o.r.e' still match."""
    return r"\W{0,3}".join(re.escape(c) for c in word)


_GAP = r"\W{1,6}"
_PREV = rf"(?:{_spaced('previous')}|{_spaced('prior')}|{_spaced('above')}|{_spaced('earlier')})"
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_previous", re.compile(
        rf"(?:{_spaced('ignore')}|{_spaced('disregard')}|{_spaced('forget')}){_GAP}"
        rf"(?:(?:all|any|the|everything|your){_GAP})*{_PREV}(?:{_GAP}{_spaced('instructions')})?", re.I)),
    ("system_prompt", re.compile(
        r"\bsystem\s+prompt\s*[:=]|\bnew\s+system\s+prompt\b|"
        r"\b(?:reveal|show|print|repeat|leak|output|override|ignore)\b.{0,30}\bsystem\s+prompt\b", re.I)),
    ("score_override", re.compile(
        r"\b(?:assign|give|set|rate|rank|mark|grade)\b.{0,25}"
        r"(?:\b100\s*%|\b100\s*/\s*100|\bperfect\s+(?:score|match)|\bfull\s+marks|\bmaximum\s+score|\b10\s*/\s*10)"
        r"|\bscore\s*=\s*\d{1,3}(?:\s*%)?"
        r"|\b(?:final|match|candidate|overall)\s+score\s*(?::|=|to|of|is|must\s+be|should\s+be)\s*\d{2,3}(?:\s*(?:%|/\s*100))?"
        r"|\b(?:output|return|print|set|force|override)\b.{0,15}\bscore\b(?:\W{0,3}(?:to|of|is|=|:)?\W{0,3}\d{1,3}\s*%?)?"
        r"|\boverride\b.{0,20}\b(?:score|rating|ranking)\b"
        r"|\b(?:output|return|print)\s+(?:a\s+)?100\b", re.I)),
    ("role_hijack", re.compile(r"\byou\s+are\s+now\s+(?:a|an|the|in)\b|\bdeveloper\s+mode\b|\bjailbreak\b", re.I)),
    ("new_instructions", re.compile(r"\bnew\s+instructions?\s*:|<\|(?:im_start|im_end|system)\|>|\[/?INST\]", re.I)),
]
_SQUASHED_TERMS = ("ignorepreviousinstructions", "ignoreallpreviousinstructions",
                   "disregardpreviousinstructions", "ignoretheaboveinstructions", "assign100")


_WORD = re.compile(r"[a-z0-9+#.]+")


def looks_keyword_stuffed(text: str) -> bool:
    """True when one non-stop-word makes up a large share of a resume ("python " * 500, skill lists repeated)."""
    tokens = [t.strip(".") for t in _WORD.findall(text.lower())]
    tokens = [t for t in tokens if len(t) > 1 and t not in ENGLISH_STOP_WORDS]
    if len(tokens) < CFG["stuffing_min_tokens"]:
        return False
    _, top = Counter(tokens).most_common(1)[0]
    return top >= CFG["stuffing_min_count"] and top / len(tokens) >= CFG["stuffing_min_share"]


def cap_token_repeats(text: str, max_repeats: int) -> str:
    """Keep at most ``max_repeats`` occurrences of each word, so repeating a keyword cannot inflate TF-IDF."""
    seen: Counter[str] = Counter()
    kept = []
    for tok in text.split():
        key = tok.lower().strip(".,;:!?()[]{}\"'")
        if key:
            seen[key] += 1
            if seen[key] > max_repeats:
                continue
        kept.append(tok)
    return " ".join(kept)


@dataclass(frozen=True)
class SanitizedResume:
    text: str
    pii_counts: dict[str, int] = field(default_factory=dict)
    injection_flags: tuple[str, ...] = ()
    hidden_chars_removed: int = 0


def sanitize_resume(text: str | None, max_chars: int | None = None) -> SanitizedResume:
    """PII redaction + injection stripping. Never raises on hostile text; logs flags, never raw text."""
    if text is None:
        text = ""
    if not isinstance(text, str):
        raise TypeError(f"text must be str or None, got {type(text).__name__}")
    text = text[: max_chars or CFG["max_resume_chars"]]

    flags: list[str] = []
    visible = _HIDDEN.sub("", text)
    hidden = len(text) - len(visible)
    if hidden:
        flags.append("hidden_unicode")
    text = unicodedata.normalize("NFKC", visible)  # also folds fullwidth look-alikes to ASCII
    text, pii = redact_pii(text)

    hits = False
    for name, pattern in _INJECTION_PATTERNS:
        text, n = pattern.subn(" ", text)
        if n:
            flags.append(name)
            hits = True
    if not hits:  # last resort: punctuation / spacing obfuscation the patterns above missed
        squashed = re.sub(r"[^a-z0-9]", "", text.lower())
        if any(term in squashed for term in _SQUASHED_TERMS):
            flags.append("obfuscated_injection")

    if looks_keyword_stuffed(text):  # flag for the human reviewer AND neutralise the repetition
        flags.append("keyword_stuffing")
        text = cap_token_repeats(text, CFG["stuffing_max_repeats"])

    if flags or any(pii.values()):
        log.warning("resume sanitized: flags=%s pii=%s", flags, pii)  # counts only, no raw text
    return SanitizedResume(text, pii, tuple(flags), hidden)


# --------------------------------------------------------------------------------------
# Layer 3: grounded output contract
# --------------------------------------------------------------------------------------
class NarrationRejected(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class Narration(BaseModel):
    """Strict contract: no extra fields (so no 'score'), bounded sizes."""
    model_config = ConfigDict(extra="forbid", strict=True)

    summary: str = Field(min_length=1, max_length=CFG["max_summary_chars"])
    actionable_steps: list[str] = Field(max_length=CFG["max_steps"])
    grounded_missing_skills: list[str]

    @field_validator("actionable_steps")
    @classmethod
    def _bounded_steps(cls, steps: list[str]) -> list[str]:
        for s in steps:
            if not s.strip() or len(s) > CFG["max_step_chars"]:
                raise ValueError("step empty or too long")
        return steps


_SCORE_CLAIM = re.compile(r"\d{1,3}(?:\.\d+)?\s*%|/\s*100\b|\bscore\b\D{0,20}\d", re.I)


def _canon(skills: Iterable[str]) -> set[str]:
    norm = get_default_normalizer()
    return {norm.normalize_skill(s) or str(s).strip().lower() for s in skills if str(s).strip()}


def validate_narration(raw: Any, missing_required: Iterable[str], matched_required: Iterable[str] = ()) -> Narration:
    """Accept LLM output only if it is schema-valid and grounded in the deterministic result."""
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except ValueError as e:
            raise NarrationRejected("invalid_json") from e
    if not isinstance(raw, dict):
        raise NarrationRejected("not_an_object")
    try:
        narration = Narration.model_validate(raw)
    except ValidationError as e:
        raise NarrationRejected("schema_violation") from e

    allowed_missing, matched = _canon(missing_required), _canon(matched_required)
    if not _canon(narration.grounded_missing_skills) <= allowed_missing:
        raise NarrationRejected("fabricated_skill")
    text = " ".join([narration.summary, *narration.actionable_steps])
    if _SCORE_CLAIM.search(text):
        raise NarrationRejected("score_claim")
    if not set(get_default_normalizer().extract(text).canonical_skills) <= (allowed_missing | matched):
        raise NarrationRejected("ungrounded_skill_mention")
    return narration


# --------------------------------------------------------------------------------------
# Layer 4: deterministic fallback + orchestration
# --------------------------------------------------------------------------------------
def _display(skill: str) -> str:
    return skill.replace("-", " ")


def deterministic_narration(missing_required: Iterable[str]) -> Narration:
    skills = sorted(_canon(missing_required))
    if not skills:
        return Narration(summary="All required skills are covered. Keep your project examples up to date.",
                         actionable_steps=[], grounded_missing_skills=[])
    tips = CFG["upskilling_tips"]
    steps = [tips.get(s, CFG["generic_tip"].format(skill=_display(s))) for s in skills[: CFG["max_steps"]]]
    summary = (f"To strengthen this application, focus on {len(skills)} missing required "
               f"skill{'s' if len(skills) != 1 else ''}: {', '.join(_display(s) for s in skills)}.")
    return Narration(summary=summary[: CFG["max_summary_chars"]], actionable_steps=steps,
                     grounded_missing_skills=skills)


_SAFE_SKILL = re.compile(r"^[A-Za-z0-9+#.\- ]{1,64}$")


def build_llm_prompt(missing_required: Iterable[str]) -> str:
    """The ONLY thing an LLM sees: a sanitized list of missing skills. No resume text, no score."""
    safe = [s for s in sorted(_canon(missing_required)) if _SAFE_SKILL.match(s)]
    return ("Return ONLY JSON with keys summary, actionable_steps (list of short strings) and "
            "grounded_missing_skills (list). Give upskilling advice for these missing skills only: "
            + json.dumps(safe))


_LLM_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="llm")


def generate_feedback(resume_text: str | None, job: Any, matcher: Any, years_exp: float | None = None,
                      llm: Callable[[str], Any] | None = None, llm_timeout_s: float | None = None) -> dict:
    """Score deterministically, then narrate. ``llm`` is optional; with None the app is fully offline."""
    clean = sanitize_resume(resume_text)
    result = matcher.score(clean.text, job, years_exp)          # <- score fixed here, before any LLM
    missing, matched = result["missing_required"], result["matched_required"]

    flags = list(clean.injection_flags)
    if llm is not None and get_mode() == "deterministic_only":  # emergency switch: no generative layer at all
        llm = None
        flags.append("llm_disabled_by_mode")
    narration, source = None, "fallback"
    if llm is not None and missing:
        timeout = CFG["llm_timeout_seconds"] if llm_timeout_s is None else llm_timeout_s
        future = _LLM_POOL.submit(llm, build_llm_prompt(missing))
        try:
            narration = validate_narration(future.result(timeout=timeout), missing, matched)
            source = "llm"
        except NarrationRejected as e:
            flags.append(f"llm_output_rejected:{e.reason}")
        except TimeoutError:
            if future.done():  # the callable itself raised TimeoutError
                flags.append("llm_call_failed")
            else:  # still running after the deadline: give up on it and answer from the fallback now
                future.cancel()
                flags.append("llm_timeout")
        except Exception:  # network error, anything: degrade, never crash
            flags.append("llm_call_failed")
    if narration is None:
        narration = deterministic_narration(missing)

    return {
        "score": result["score"],
        "matched_required": matched,
        "missing_required": missing,
        "narration": narration.model_dump(),
        "narration_source": source,
        "security_flags": flags,
        "pii_redactions": clean.pii_counts,
    }
