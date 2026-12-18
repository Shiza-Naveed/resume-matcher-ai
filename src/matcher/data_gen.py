"""Seeded synthetic data generator: candidates, jobs and application outcomes.

Determinism rules (so two runs with the same seed are byte-identical):
  * a private ``random.Random(seed)`` is used - never the global RNG
  * no wall-clock time; all timestamps derive from a fixed ``WINDOW_START``
  * JSONL is written with ``sort_keys=True`` and ``\\n`` line endings
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

N_CANDIDATES = 300
N_JOBS = 60
N_OUTCOMES = 1200

# Six-month window: Jan-Apr train, May val, Jun test (see Week 1 RFC).
WINDOW_START = datetime(2025, 1, 1, 0, 0, 0)
WINDOW_END = datetime(2025, 6, 30, 23, 59, 59)

# canonical skill -> messy surface forms seen in the wild
SKILL_VARIANTS: dict[str, list[str]] = {
    "python": ["Python", "python", "python ", "PYTHON", "Python3", "py"],
    "node.js": ["Node.js", "NodeJS", "nodejs", "node js", "Node"],
    "vue": ["Vue.js", "Vue3", "vuejs", "Vue 3", "vue"],
    "react": ["React", "ReactJS", "react.js", "react "],
    "javascript": ["JavaScript", "javascript", "JS", "Java Script"],
    "typescript": ["TypeScript", "typescript", "TS"],
    "scikit-learn": ["scikit-learn", "sklearn", "Scikit Learn", "sci-kit learn"],
    "postgresql": ["PostgreSQL", "Postgres", "postgres ", "psql"],
    "sql": ["SQL", "sql", "Sql "],
    "fastapi": ["FastAPI", "fastapi", "Fast API"],
    "docker": ["Docker", "docker ", "DOCKER"],
    "kubernetes": ["Kubernetes", "k8s", "K8s"],
    "aws": ["AWS", "aws", "Amazon Web Services"],
    "pandas": ["pandas", "Pandas", "pandas "],
    "pytorch": ["PyTorch", "pytorch", "torch"],
    "git": ["Git", "git", "GitHub"],
    "java": ["Java", "java ", "JAVA"],
    "machine learning": ["Machine Learning", "ML", "machine-learning"],
}
CANONICAL_SKILLS = sorted(SKILL_VARIANTS)

CITIES = ["Berlin", "Austin", "Toronto", "London", "Bangalore", "Sydney",
          "Lagos", "Warsaw", "Seattle", "Singapore", "Nairobi", "Lisbon"]
TITLES = ["Backend Engineer", "Frontend Engineer", "Data Scientist",
          "ML Engineer", "Full Stack Developer", "DevOps Engineer",
          "Data Analyst", "Software Engineer"]
LEVEL_PREFIX = ["", "Junior ", "Senior "]


def _messy(rng: random.Random, canonical: str) -> str:
    return rng.choice(SKILL_VARIANTS[canonical])


def _make_candidate(rng: random.Random, i: int) -> dict:
    # ~25% fresh grads / sparse profiles
    if rng.random() < 0.25:
        years, n_skills = 0, rng.randint(1, 3)
    else:
        years = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 15])
        n_skills = rng.randint(3, 9)
    canon = rng.sample(CANONICAL_SKILLS, n_skills)
    raw = [_messy(rng, c) for c in canon]
    if years == 0:
        resume = (f"Recent graduate. Coursework and projects using "
                  f"{', '.join(s.strip() for s in raw)}.")
    else:
        resume = (f"{years} years of experience building software. "
                  f"Hands-on with {', '.join(s.strip() for s in raw)}. "
                  f"Based in {{city}}.")
    city = rng.choice(CITIES)
    return {
        "candidate_id": f"cand_{i:04d}",
        "city": city,
        "years_exp": years,
        "raw_skills": raw,
        "resume_text": resume.replace("{city}", city),
    }


def _make_job(rng: random.Random, i: int, span_days: int) -> dict:
    n_req = rng.randint(2, 4)
    n_pref = rng.randint(1, 3)
    pool = rng.sample(CANONICAL_SKILLS, n_req + n_pref)
    created = WINDOW_START + timedelta(days=rng.randint(0, span_days - 15),
                                       seconds=rng.randint(0, 86399))
    return {
        "job_id": f"job_{i:03d}",
        "title": rng.choice(LEVEL_PREFIX) + rng.choice(TITLES),
        "required_skills": [_messy(rng, c) for c in pool[:n_req]],
        "preferred_skills": [_messy(rng, c) for c in pool[n_req:]],
        "created_at": created.isoformat() + "Z",
        "_req_canon": pool[:n_req],      # stripped before returning
        "_pref_canon": pool[n_req:],
    }


def _canon_set(raw_skills: list[str]) -> set[str]:
    lookup = {v.strip().lower(): k for k, vs in SKILL_VARIANTS.items() for v in vs}
    lookup.update({k: k for k in SKILL_VARIANTS})
    return {lookup[s.strip().lower()] for s in raw_skills if s.strip().lower() in lookup}


def generate_dataset(seed: int = 42) -> dict[str, list[dict]]:
    """Return ``{"candidates": [...], "jobs": [...], "outcomes": [...]}``."""
    rng = random.Random(seed)
    span_days = (WINDOW_END - WINDOW_START).days

    candidates = [_make_candidate(rng, i) for i in range(N_CANDIDATES)]
    jobs_full = [_make_job(rng, i, span_days) for i in range(N_JOBS)]
    cand_skills = {c["candidate_id"]: _canon_set(c["raw_skills"]) for c in candidates}

    seen: set[tuple[str, str]] = set()
    outcomes: list[dict] = []
    while len(outcomes) < N_OUTCOMES:
        c = rng.choice(candidates)
        j = rng.choice(jobs_full)
        key = (c["candidate_id"], j["job_id"])
        if key in seen:
            continue
        seen.add(key)

        created = datetime.fromisoformat(j["created_at"].rstrip("Z"))
        applied = created + timedelta(days=rng.randint(0, 14),
                                      seconds=rng.randint(0, 86399))
        if applied > WINDOW_END:
            applied = WINDOW_END - timedelta(seconds=rng.randint(0, 86399))

        have = cand_skills[c["candidate_id"]]
        req, pref = set(j["_req_canon"]), set(j["_pref_canon"])
        fit = 0.7 * len(have & req) / len(req) + 0.3 * len(have & pref) / len(pref)
        p = 0.04 + 0.5 * fit          # noisy: fit raises, never guarantees
        outcomes.append({
            "candidate_id": c["candidate_id"],
            "job_id": j["job_id"],
            "applied_at": applied.isoformat() + "Z",
            "shortlisted": 1 if rng.random() < p else 0,
        })

    outcomes.sort(key=lambda o: (o["applied_at"], o["candidate_id"], o["job_id"]))
    jobs = [{k: v for k, v in j.items() if not k.startswith("_")} for j in jobs_full]
    return {"candidates": candidates, "jobs": jobs, "outcomes": outcomes}


def write_dataset(out_dir: str | Path = "data/synthetic", seed: int = 42) -> dict[str, int]:
    """Write ``candidates.jsonl``, ``jobs.jsonl``, ``outcomes.jsonl``; return row counts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = generate_dataset(seed)
    for name, rows in data.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    return {k: len(v) for k, v in data.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic matcher data.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/synthetic")
    args = ap.parse_args()
    counts = write_dataset(args.out, args.seed)
    print(f"seed={args.seed} -> {args.out}: {counts}")


if __name__ == "__main__":
    main()
