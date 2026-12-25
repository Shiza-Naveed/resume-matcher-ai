# Model Card: Resume-to-Job Matching Assistant (`hybrid-v1.0`)

> **This is a human-in-the-loop decision-support tool. It must NEVER be used to automatically reject, filter out or rank-and-discard candidates. Every shortlist or rejection decision requires review by a human recruiter.**

## 1. Model Details

| Field | Value |
|---|---|
| Version | `hybrid-v1.0` (emergency fallback: `deterministic-v1.0`) |
| Type | Explainable rule-weighted scorer. **Not a trained neural model**: the weights are hand-set priors in `config/ranking_config.json` |
| Score (0-100) | `100 x (0.55 mandatory-skill coverage + 0.20 preferred-skill coverage + 0.15 TF-IDF cosine + 0.10 experience alignment)`. Capped at **55.0** if mandatory coverage is below 50%. **0.0** if no recognised skill is found |
| Components | Skill taxonomy (94 skills, 165 aliases, token-boundary matching) + TF-IDF similarity (`sublinear_tf=True`, 1-2 grams, English stop words) + saturating experience alignment |
| Safety layers | PII redaction (CNIC, phone, email), prompt-injection stripping, keyword-stuffing flag, strict output schema, LLM deadline with deterministic fallback |
| Output | `score`, matched and missing required/preferred skills, per-component `breakdown`, `security_flags`, `warnings`, `model_version`, `latency_ms`, `request_id` |

**Training data provenance: 100% synthetic.** No real candidate or employer data was used anywhere. The weights are not learned. The TF-IDF vocabulary is fitted on 72 synthetic dev resumes plus 12 synthetic job texts (Golden Set v1, seed 2026). The Week 1 generator (seed 42: 300 candidates, 60 jobs, 1,200 outcomes) supported development. Evaluation labels come from a written 0-3 rubric and the set is frozen with a SHA-256 manifest.

## 2. Intended Use and Out-of-Scope Uses

**Intended use:** decision support. (1) Ranking candidates for one job inside a recruiter's own workflow. (2) Explaining skill gaps. (3) Giving candidates skill-gap guidance.

**Out of scope (do not use for):**
- Automated hiring or rejection decisions, or any decision made without human review
- Fixed score cut-offs as automatic filters (see the fresh-graduate slice below)
- Using any protected attribute, or a proxy such as name, city, age or university, as a signal
- Non-technical roles (the taxonomy covers tech skills only) or non-English resumes (they score 0.0 with a warning)
- Comparing scores across different jobs, or across `hybrid` and `deterministic` modes
- Legal or compliance determinations

## 3. Offline Performance and Fairness Summary

Measured on the Golden Set v1 (120 synthetic pairs, 12 jobs, 4 role families; ranked per job). Reproduce with `PYTHONPATH=src python scripts/model_card_metrics.py`.

| Metric | Keyword baseline | **Hybrid v1.0** | Deterministic fallback |
|---|---|---|---|
| NDCG@10 dev / holdout | 0.927 / 0.920 | **0.972 / 0.989** | 0.989 / 0.987 |
| Precision@5 dev / holdout | 0.750 / 0.750 | **0.850 / 0.900** | 0.850 / 0.900 |
| Four-fifths `impact_ratio` (8 name+city groups, 24 identical resumes each, cut-off 60) | n/a | **1.0** (passes, all groups 0.417) | same rules |
| Latency, end-to-end p50 / p95 / p99 (100 requests, 1 vCPU sandbox) | n/a | **2.80 / 4.11 / 4.82 ms** | 1.89 / 2.98 / 3.86 ms |

Release gates (enforced in CI): NDCG@10 >= 0.80, Precision@5 >= 0.75, four-fifths pass, injection never changes a score. 341 tests pass offline.

**Honest reading:** the deterministic fallback ranks as well as the hybrid on this synthetic set, so the TF-IDF layer's added value is **unproven**. The set is small (12 jobs) and its labels follow a skill-coverage rubric, so these numbers are an upper bound on real-world quality.

**Fairness scope:** the audit is *counterfactual*: identical resumes that differ only in name, city or pronouns get exactly the same score (difference 0.0). It does **not** prove fair outcomes on real populations; no real demographic data was used.

## 4. Known Failure Slices

| Slice | Evidence (shortlist cut-off 60) | Effect |
|---|---|---|
| **Sparse fresh-graduate resumes** (0 years, 1-3 skills) | 0 of 7 relevant candidates reach 60 (recall 0.00) | Experience alignment gives 0 points to a fresh graduate for any job with a minimum above 0, so strong juniors fall under fixed cut-offs. Use per-job top-k review, not a fixed cut-off |
| **Large seniority gap** (2+ levels) | 5 of 12 non-relevant pairs (false-shortlist rate 0.42) still score above 60 | Skill coverage dominates; under-qualification is only worth 10% of the score |
| **Niche or unlisted skills** | A candidate with all 4 required skills, one not in the taxonomy: score 85.0 falls to 71.25 (-13.75) | A skill outside the taxonomy can never match, even if written on the resume |
| Short resumes | Recall 0.76 vs 0.84 for long resumes | Less text, less similarity evidence |
| Non-English or emoji-only text | Score 0.0 plus `no_recognized_skills` | Intended: no evidence, no points |
| Fabricated experience | A skill list repeated 125 times scores the same as listing it once | Claims cannot be verified; a human must check |

## 5. Production Drift Alerts

Thresholds live in `config/monitoring_config.json`; the metric code is `src/matcher/monitoring.py`.

| Alert | Fires when | Window | Severity | Meaning and first action |
|---|---|---|---|---|
| `unknown_skill_rate` | **> 15%** | 24 h | ticket | Share of requested job skills the taxonomy cannot map: new frameworks are emerging. Review the unmapped strings and add aliases to `data/taxonomy.json` |
| `score_distribution PSI` | **> 0.20** | 24 h vs 14-day baseline | ticket | The score population shifted. Check the input mix and recent deploys or config changes |
| `p95_latency` | **> 200 ms** | 5 min | page | Target is 150 ms. If hybrid mode is slow, switch to `deterministic_only` (see `RUNBOOK.md`) |

## 6. Risks, Legal Context and Maintenance

- **Regulatory context:** employment AI is high-risk under the EU AI Act, and US hiring audits (EEOC) use the four-fifths rule. This card is documentation to support those reviews; it is not a compliance certificate.
- **Residual risks (see `docs/RED_TEAM_LOG.md`):** fabricated experience claims, and pattern-based injection detection that cannot catch every paraphrase or look-alike alphabet.
- **Re-evaluate** after any taxonomy, weight, `model_version` or threshold change, and whenever an alert fires.
