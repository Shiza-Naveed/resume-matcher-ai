# feat: Week 3 hybrid matcher + baseline comparison on the Golden Set

## What
- `src/matcher/ranking/hybrid_matcher.py`: explainable hybrid scorer
  `100 * (0.55*mandatory_coverage + 0.20*preferred_coverage + 0.15*tfidf_cosine + 0.10*experience_alignment)`
  with the guardrail: mandatory coverage < 0.50 caps the score at 55.0
- `config/ranking_config.json`: weights, cap and TF-IDF settings (`sublinear_tf=True, ngram_range=(1,2), stop_words="english"`); validated on load, no magic numbers in code
- Returns `score`, matched/missing required and preferred skills, per-component `breakdown` (incl. cap adjustment), `model_version`
- `baseline.py` (pure keyword overlap), `metrics.py` (Precision@k, NDCG@k), `evaluate.py` (offline comparison)
- Golden Set v1 (`data/golden/golden_v1/`): 120 labeled pairs, 4 role families, SHA-256 manifest, dev 72 / holdout 48 split by job and candidate; rebuild with `scripts/build_golden_set.py`
- IDF is fitted on dev resumes and job texts only, so the holdout is never used for fitting

## Benchmark (same Golden Set, same ranking protocol: per-job ranking, P@5 relevant = label >= 2)
| Model | Split | Precision@5 | NDCG@10 |
|---|---|---|---|
| Baseline (keyword overlap) | dev | 0.750 | 0.927 |
| Baseline (keyword overlap) | holdout | 0.750 | 0.920 |
| Hybrid matcher | dev | 0.850 | 0.972 |
| Hybrid matcher | holdout | 0.900 | 0.989 |

Caveat: the set is small (12 jobs) and synthetic, and its labels follow a skill-coverage rubric, so the
gap is an upper bound on real-world gains.

## How to verify
    pip install -r requirements.txt
    PYTHONPATH=src python -m matcher.ranking.evaluate
    pytest -q

## pytest summary
    69 passed  (38 earlier + 31 new: cap, 0-100 bounds, breakdown, metrics, golden-set integrity)
