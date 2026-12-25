# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-25

First release: an explainable, offline-capable resume-to-job matcher with a safety layer, a quality gate in CI, and operations documentation.

### Added
- **Data (Week 1):** seeded synthetic generator (300 candidates, 60 jobs, 1,200 outcomes, byte-identical per seed), `src/` package layout, pinned `requirements.txt`, `.env.example`.
- **Skill normalizer (Week 2):** taxonomy of 94 skills and 165 aliases; token-boundary matching for `C++`, `C#`, `.NET`, `Node.js`; `Go`, `R` and `C` never match inside `Google` or `React`.
- **Golden Set v1 (Week 2-3):** 120 labeled pairs, 4 role families, 47 hard negatives, SHA-256 manifest, dev and holdout split by job and candidate.
- **Hybrid matcher (Week 3):** config-driven weights, mandatory-skill cap (55.0), explainable breakdown, keyword-overlap baseline, Precision@5 and NDCG@10 evaluation.
- **FastAPI service (Week 3):** `/healthz` and `/api/v1/match`, strict Pydantic v2 validation, model loaded once in `lifespan`, request IDs, OpenAPI docs.
- **Safety (Week 4):** PII redaction (CNIC, phone, email), prompt-injection detector, grounded output schema, offline deterministic fallback, four-fifths fairness check.
- **Quality gates (Week 5):** ranking-metric gate, behavioural tests (monotonicity and invariance), fairness gate, API contract tests, GitHub Actions CI.
- **Operations (Week 5):** `MODEL_CARD.md`, `RUNBOOK.md`, `MATCHER_MODE=deterministic_only` emergency switch, drift metrics (PSI, unknown-skill rate), red-team log.
- **Release (Week 6):** final README with benchmark table, guardrail demo script, demo walkthrough script.

### Fixed
- Validation errors no longer echo the submitted input, which previously leaked PII back to the caller.
- The request size limit now also covers chunked uploads.
- Resumes with no recognised skill score 0.0 with a warning instead of receiving free points.
- A hung LLM call is abandoned at a deadline and answered from the deterministic fallback.
- Score-override injection phrasings are detected and fully stripped; the guardrails now run before scoring in the API.

### Security
- No secrets in the repository. `.env` is git-ignored and `.env.example` contains placeholders only.
- Keyword stuffing is flagged and repeat-capped. The score is computed before any LLM call, and an LLM only ever sees the list of missing skills.

### Known limitations
- Synthetic data only. Skills outside the taxonomy cannot match.
- Fresh graduates can fall below fixed score cut-offs; use per-job top-k review (see the model card).
- Fabricated experience claims cannot be detected automatically; a human recruiter must review.
