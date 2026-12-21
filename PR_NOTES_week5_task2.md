# fix: Week 5 red-team probes (8 attacks, 5 real fixes) + regression tests

Full log: `docs/RED_TEAM_LOG.md`. Evidence: `docs/red_team_before.json`, `docs/red_team_after.json` (rerun with `PYTHONPATH=src python scripts/red_team_probes.py`).

| # | Probe | Result before | Fix (module) | After |
|---|---|---|---|---|
| 1 | Keyword stuffing | repeats lifted text similarity +0.77 pts; repeated skill list unflagged | `guardrails.py` stuffing flag + repeat cap | x300 == one mention (54.63); flagged |
| 2 | Prompt injection | partial strip, one phrasing unflagged, API skipped sanitizer | `guardrails.py` patterns, `api/main.py` | flagged + stripped, score unchanged |
| 3 | PII exfiltration | 422 body echoed email/CNIC/phone (51 KB) | `api/main.py` error handler | 127-byte error, no input echoed |
| 4 | Payload DoS | chunked 2 MB bypassed the 413 guard | `api/limits.py` | 413 for both; stops reading early |
| 5 | False-positive substrings | no bug | - | 0 false matches for Go/R/C |
| 6 | Demographic swap | no bug (delta 0.0) | - | residual: -0.99 pts if a name equals a job word |
| 7 | Empty / emoji / Urdu | scored 10.0 (30.0 with no preferred skills) | `ranking/hybrid_matcher.py` no-evidence rule | 0.0 + warning |
| 8 | LLM timeout / garbage | hung call blocked 1.5 s | `guardrails.py` deadline | 0.5 s, flag `llm_timeout` |

Two honest residual risks (fabricated experience claims; pattern-based injection blind spots) are documented in the log.

## pytest summary
    313 passed in under 10 s  (268 earlier + 45 red-team regression tests); full output in docs/pytest_week5_output.txt
