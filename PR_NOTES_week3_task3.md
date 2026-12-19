# feat: Week 3 FastAPI matching service

## What
- `src/matcher/api/main.py`: FastAPI app. Normalizer + hybrid matcher + TF-IDF are loaded **once at startup** via `lifespan` (stored on `app.state`), never per request.
- `GET /healthz` -> `{"status": "ok", "model_version": "hybrid-v1.0"}`
- `POST /api/v1/match` -> score, matched/missing required + preferred skills, breakdown, `capped`, `model_version`, `latency_ms`, `request_id`
- `src/matcher/api/schemas.py`: strict Pydantic v2 models (`extra="forbid"`, `strict=True`). Rejects: >100 skills, resume >50 KB (measured in UTF-8 bytes), wrong types, negative or absurd years, blank text, unknown fields. Control characters are stripped from resume text.
- `config/api_config.json`: all limits and the title -> seniority map (no magic numbers). Bodies over 256 KB get 413 before parsing.
- `X-Request-ID` header is echoed (if safe) or generated, and returned in the body and response header.
- OpenAPI/Swagger at `/docs` with a request example and documented 413/422 responses.

## Run it
    pip install -r requirements.txt
    PYTHONPATH=src uvicorn matcher.api.main:app --reload
    open http://127.0.0.1:8000/docs

## curl proof (real output)
    $ curl http://127.0.0.1:8000/healthz
    {"status":"ok","model_version":"hybrid-v1.0"}

    $ curl -X POST http://127.0.0.1:8000/api/v1/match -H "Content-Type: application/json" \
      -d '{"candidate_resume":"BSCS grad skilled in Python, SQL, FastAPI, Git...","candidate_years_exp":1.5,"job_title":"Junior AI Engineer","required_skills":["python","fastapi","sql","docker"],"preferred_skills":["pytest","redis"]}'
    {"score": 53.75, "matched_required": ["fastapi","python","sql"], "missing_required": ["docker"],
     "matched_preferred": [], "missing_preferred": ["pytest","redis"],
     "breakdown": {"mandatory_skills": 41.25, "preferred_skills": 0.0, "text_similarity": 2.5,
                   "experience": 10.0, "mandatory_cap_adjustment": 0.0},
     "capped": false, "model_version": "hybrid-v1.0", "latency_ms": 1.79, "request_id": "req_b8fc14"}

    $ curl -X POST ... -d '{"candidate_years_exp": "1.5", ...}'
    HTTP 422  {"detail":[{"type":"float_type","loc":["body","candidate_years_exp"],"msg":"Input should be a valid number", ...}]}

## Tests (`fastapi.testclient.TestClient`)
Health + lifespan (model loaded once), valid match, all-skills-matched, all-missing (capped at 55), messy skill strings,
request-id echo, 15 invalid payloads -> 422, malformed JSON, 101 skills -> 422, exactly 100 -> 200,
resume over 50 KB -> 422 (also multibyte), exactly at limit -> 200, 413 for huge bodies, OpenAPI routes.

## pytest summary (clean venv, exact pinned requirements.txt)
    109 passed  (69 earlier + 40 new)
