# Smart Resume-to-Job Matching Assistant

[![CI](https://github.com/YOUR-USERNAME/resume-matcher-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR-USERNAME/resume-matcher-ai/actions)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

An **explainable** resume-to-job matcher. Instead of a black-box "64% match", every score comes with the skills that matched, the skills that are missing, and a point-by-point breakdown. It runs on a laptop CPU with **zero paid API keys**.

> **Human-in-the-loop decision support.** This tool ranks and explains. It must never be used to automatically reject candidates; every hiring decision needs a human recruiter. See [MODEL_CARD.md](MODEL_CARD.md).

**Demo (3-5 min walkthrough):** [paste your Loom or YouTube link here](#)

## Benchmark

Frozen Golden Set (120 synthetic pairs, 12 jobs, 4 role families, ranked per job; reproduce with `PYTHONPATH=src python -m matcher.ranking.evaluate`).

| Model | NDCG@10 (dev / holdout) | Precision@5 (dev / holdout) |
|---|---|---|
| Keyword-overlap baseline | 0.927 / 0.920 | 0.750 / 0.750 |
| **Hybrid matcher (v1.0)** | **0.972 / 0.989** | **0.850 / 0.900** |
| Deterministic fallback (rollback mode) | 0.989 / 0.987 | 0.850 / 0.900 |

| Check | Result |
|---|---|
| Four-fifths fairness (8 name and city groups, identical resumes) | impact ratio **1.0**, passes |
| Latency, end to end (100 requests, 1 CPU core) | p50 2.8 ms, p95 4.1 ms, p99 4.8 ms |
| Test suite | **341 tests pass**, fully offline, about 10 s on one CPU core |
| Red-team probes | 8 attacks run, 5 real bugs found and fixed ([log](docs/RED_TEAM_LOG.md)) |

**Honest caveats:** the data is synthetic and small, and the labels follow a skill-coverage rubric, so treat these numbers as an upper bound. The deterministic fallback ranks as well as the hybrid here, so the TF-IDF layer's added value is unproven. Known failure slices (fresh graduates, seniority gaps, skills outside the taxonomy) are listed in the [model card](MODEL_CARD.md).

## How it works

```mermaid
flowchart LR
  A["Resume + job"] --> B["Guardrails: PII redaction, injection strip"]
  B --> C["Skill normalizer: 94 skills, 165 aliases"]
  C --> D["Hybrid scorer"]
  D --> E["Explainable JSON: score, matched and missing skills, breakdown"]
  D --> F["Optional LLM tips: grounded schema, offline fallback"]
```

`score = 100 x (0.55 mandatory-skill coverage + 0.20 preferred coverage + 0.15 TF-IDF similarity + 0.10 experience)`, capped at 55 when fewer than half of the required skills match. All weights live in [config/ranking_config.json](config/ranking_config.json).

## Quick start (3 steps)

```bash
# 1. Create an environment and install the pinned dependencies
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run the full test suite (offline, no API keys)
pytest -v

# 3. Start the API, then open http://127.0.0.1:8000/docs
PYTHONPATH=src uvicorn matcher.api.main:app --reload    # Windows PowerShell: $env:PYTHONPATH="src"
```

## Try the API

```bash
curl -X POST http://127.0.0.1:8000/api/v1/match -H "Content-Type: application/json" -d '{
  "candidate_resume": "AI engineer with 3 years of experience. Skills: Python, FastAPI, SQL, Docker, Pytest, Redis. Deployed a production REST service.",
  "candidate_years_exp": 3, "job_title": "Junior AI Engineer",
  "required_skills": ["python", "fastapi", "sql", "docker"], "preferred_skills": ["pytest", "redis"]}'
```

- **Strong match:** score 95.18, no missing skills.
- **Low match** (a marketing graduate who is only learning Python): score 15.72, missing `docker`, `fastapi` and `sql`.

Safety demo: `PYTHONPATH=src python scripts/demo_guardrails.py` shows a resume with a CNIC, phone, email and a prompt injection being redacted and neutralised, with the score unchanged.

## Safety and operations

- **Guardrails:** PII redaction (CNIC, phone, email), prompt-injection stripping, keyword-stuffing flag, strict grounded output schema, LLM deadline with deterministic fallback.
- **Emergency rollback:** `MATCHER_MODE=deterministic_only` switches off the TF-IDF and LLM layers in seconds. See [RUNBOOK.md](RUNBOOK.md).
- **Drift alerts:** unknown-skill rate above 15%, score PSI above 0.20, p95 latency above 200 ms ([monitoring](src/matcher/monitoring.py)).
- **No secrets:** [.env.example](.env.example) has placeholders only, and `.env` is git-ignored.

## Project layout

```
src/matcher/    data_gen.py | taxonomy/ (normalizer) | ranking/ (hybrid matcher, metrics, evaluate)
                safety/ (guardrails, fairness) | api/ (FastAPI) | monitoring.py | mode.py
config/         ranking, API, guardrails and monitoring settings (no magic numbers in code)
data/           taxonomy.json, synthetic data, golden/golden_v1 (SHA-256 manifest)
tests/          normalizer, eval gate, behavioural, fairness, guardrails, API, red-team regressions
scripts/        benchmark, golden-set builder, red-team probes, demo
docs/           RED_TEAM_LOG.md, DEMO_SCRIPT.md
```

## Reproducibility

Synthetic data uses fixed seeds (42 for the generator, 2026 for the golden set) and byte-identical output, checked by tests. The golden set is frozen with a SHA-256 manifest that a test re-verifies, and a separate holdout split is used once per milestone.

See [CHANGELOG.md](CHANGELOG.md) for release history.
