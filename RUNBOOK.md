# On-Call Runbook: Resume Matching API

**Goal: disable every learned or generative layer in 30 seconds while keeping basic skill matching online.**

## 30-Second Emergency Rollback

Use when: output looks wrong or biased, a drift alert fires with user impact, the LLM or text layer misbehaves, or hybrid p95 latency stays above 200 ms.

| Seconds | Step | Command |
|---|---|---|
| 0-10 | **1. Set the flag** | `export MATCHER_MODE=deterministic_only` |
| 10-20 | **2. Restart the service** (measured restart to healthy: 1.2-1.4 s) | `pkill -f "uvicorn matcher.api.main"; MATCHER_MODE=deterministic_only PYTHONPATH=src nohup uvicorn matcher.api.main:app --host 0.0.0.0 --port 8000 &` |
| 20-30 | **3. Verify** (all four must pass) | see below |

Tested form: plain `uvicorn` as above. If you run Docker or systemd, put the same variable in the service environment and restart (for example `MATCHER_MODE=deterministic_only docker compose up -d --force-recreate api`, or `MATCHER_MODE=deterministic_only` in the service's env file then `systemctl restart`). I did not run those two forms.

### Verification checks

```bash
curl -s localhost:8000/healthz
# expect: {"status":"ok","model_version":"deterministic-v1.0"}

curl -s -X POST localhost:8000/api/v1/match -H "Content-Type: application/json" \
  -d '{"candidate_resume":"Skills: Python, SQL, FastAPI","candidate_years_exp":2,"job_title":"Junior AI Engineer","required_skills":["python","fastapi","sql","docker"],"preferred_skills":["pytest"]}'
# expect: "model_version":"deterministic-v1.0", breakdown.text_similarity == 0.0, missing_required == ["docker"]

# expect log lines containing: mode=deterministic_only
# expect p95 well under 200 ms:  python scripts/benchmark_latency.py --n 100
```

An unknown or misspelled `MATCHER_MODE` value also fails safe to `deterministic_only`.

### What changes

| Stays online | Switched off |
|---|---|
| Taxonomy skill matching, mandatory-skill cap (55.0), explainable breakdown, PII redaction, injection stripping, all input validation and size limits | TF-IDF text similarity (weight 0, the other weights are renormalised to sum to 1) and any LLM narration (the app falls back to rule-based tips) |

Quality is unchanged on the golden set (NDCG@10 0.989 / 0.987, Precision@5 0.85 / 0.90) and p95 latency drops from 4.1 ms to 3.0 ms.

### Expected side effects (do not mistake them for a new incident)

- **Absolute scores rise by about 5 points on average** (mean +5.2, max +14.3 on the golden set) because the remaining weights are renormalised. Rank order is preserved.
- **The `score_psi` alert will fire** (PSI 0.77 between the two modes). That is expected: re-baseline after the rollback.
- A fixed shortlist cut-off of 60 admits **56 of 120** candidates instead of 48 (+17%). Raise the cut-off, or review per-job top-k, until you return to hybrid.

## Return to Hybrid

```bash
unset MATCHER_MODE; pkill -f "uvicorn matcher.api.main"; PYTHONPATH=src nohup uvicorn matcher.api.main:app --host 0.0.0.0 --port 8000 &
curl -s localhost:8000/healthz     # expect model_version hybrid-v1.0
```

## Roll Back the Code (if the flag is not enough)

```bash
git tag -a v1.0.0 -m "known-good release"      # do this once, on the release commit
git checkout v1.0.0 && pip install -r requirements.txt   # roll back to a tagged release
pytest -q                                      # must be green before restarting the service
```

## Alert Response

| Alert | Threshold | Response |
|---|---|---|
| `unknown_skill_rate` | > 15% (24 h) | No rollback. Read the `skills_unknown` log counts, list the unmapped strings, add aliases to `data/taxonomy.json`, run `pytest -q`, deploy |
| `score_psi` | > 0.20 (24 h vs 14-day baseline) | Check for a recent deploy, config or traffic-mix change. If after a rollback, expected. Otherwise run `scripts/model_card_metrics.py` and compare; roll back if quality dropped |
| `p95_latency_ms` | > 200 ms (5 min) | Page. Check CPU and request sizes, then switch to `deterministic_only` |

## After the Incident

Write down: time, trigger, mode switched, verification results, decision log. Record `MODEL_CARD.md` changes and rerun `pytest -q` before going back to hybrid. Reminder: this tool only supports recruiters; it never rejects anyone on its own.
