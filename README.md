# resume-matcher-ai

Smart Resume-to-Job Matching Assistant. Week 1 bootstrap: a deterministic synthetic
dataset generator plus a reproducibility test. CPU only, **no paid API keys**.

## Setup (3 steps)

```bash
# 1. Create and activate a virtual environment, then install pinned deps
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Generate the data (seed=42 -> byte-identical every run)
PYTHONPATH=src python -m matcher.data_gen            # Windows PowerShell: $env:PYTHONPATH="src"

# 3. Run the tests
pytest -q
```

Optional: `cp .env.example .env` (placeholders only; never commit `.env`).

## Expected output

```
seed=42 -> data/synthetic: {'candidates': 300, 'jobs': 60, 'outcomes': 1200}
```

| File | Rows | Fields |
|---|---|---|
| `candidates.jsonl` | 300 | candidate_id, city, years_exp, raw_skills, resume_text |
| `jobs.jsonl` | 60 | job_id, title, required_skills, preferred_skills, created_at |
| `outcomes.jsonl` | 1200 | candidate_id, job_id, applied_at, shortlisted (0/1; ~18% positive) |

`pytest -q` should report `7 passed`.

## Synthetic realism

- Messy skill strings: `"Python"`, `"python "`, `"Node.js"` vs `"NodeJS"`, `"sklearn"`, `"k8s"`.
- ~25% fresh-grad / sparse profiles (0 years, 1-3 skills).
- Timestamps span Jan-Jun 2025 (Jan-Apr train, May val, Jun test); every `applied_at` is on or after its job's `created_at`.
- `shortlisted` is noisy but correlated with required/preferred skill overlap.

## Run the API

```bash
PYTHONPATH=src uvicorn matcher.api.main:app --reload     # Windows PowerShell: $env:PYTHONPATH="src"
# Swagger UI: http://127.0.0.1:8000/docs
curl http://127.0.0.1:8000/healthz
curl -X POST http://127.0.0.1:8000/api/v1/match -H "Content-Type: application/json" \
  -d '{"candidate_resume":"BSCS grad skilled in Python, SQL, FastAPI, Git...","candidate_years_exp":1.5,"job_title":"Junior AI Engineer","required_skills":["python","fastapi","sql","docker"],"preferred_skills":["pytest","redis"]}'
```

Limits (config/api_config.json): at most 100 skills per list, 50 KB resume text, 413 for bodies over 256 KB.

## Layout

```
src/matcher/   data_gen.py (Week 1) | taxonomy/ (W2) | ranking/ (W3) | api/ (W3) | safety/ (W4)
tests/         test_data_gen.py
data/synthetic generated JSONL
```

## Reproducibility

`generate_dataset(seed)` uses a private `random.Random(seed)`, no wall-clock time, and
`sort_keys=True` JSON, so two runs produce byte-identical files.
