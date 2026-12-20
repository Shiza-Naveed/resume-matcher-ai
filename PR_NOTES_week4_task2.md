# feat: Week 4 safety guardrails (PII redaction, prompt-injection defence, grounded output, offline fallback)

## What (`src/matcher/safety/guardrails.py`)
1. **PII redactor**: CNIC (`12345-1234567-1` and 13 digits), Pakistani mobiles (`03xx-xxxxxxx`, `+92 3xx xxxxxxx`), and emails become `[REDACTED_CNIC]`, `[REDACTED_PHONE]`, `[REDACTED_EMAIL]` before any scoring, LLM call or log.
2. **Prompt-injection guard**: flags and strips "ignore previous instructions", "system prompt:", "assign 100%", role hijacks and chat-template markers. Also removes zero-width/bidi characters, folds fullwidth look-alikes (NFKC), and catches letter-spaced text (`i g n o r e`). Logs flag names and counts only, never raw text, and never crashes.
3. **Grounded output contract**: strict Pydantic schema (`summary`, `actionable_steps`, `grounded_missing_skills`, `extra="forbid"`). Rejects fabricated skills, extra fields such as `score`, score claims in prose (`100%`, `score: 98`), and recommendations of skills that are not actually missing.
4. **Offline fallback**: deterministic upskilling tips generated from `missing_required` (tips in `config/guardrails_config.json`). Works with no API key and no network.

## Architecture rule
`generate_feedback()` computes the numeric score deterministically **first**. The LLM only ever sees a sanitized list of missing skills (never resume text, PII or the score), so an injected prompt cannot change a score. Any LLM failure or rejected output degrades to the fallback.

## Red-team tests (`tests/test_guardrails.py`, 53 test cases)
Injection variants (case, spacing, zero-width, fullwidth, chat markers), benign look-alike resumes that must NOT be flagged, PII formats and false positives, ReDoS-style long inputs, fabricated skills, score overrides, malformed JSON, malicious and failing LLM stubs, no-network fallback, PII absent from logs.

## Known limits
- Detection is pattern-based. Cyrillic look-alike letters are not folded, so treat flags as a signal, not a guarantee. The score-first design is what makes attacks harmless.
- The module takes an `llm` callable; no vendor client is bundled, so the default path is fully offline.

## How to verify
    pip install -r requirements.txt
    pytest -q

## pytest summary
    162 passed  (109 earlier + 53 new)
