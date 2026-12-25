"""Offline comparison on the Golden Set: keyword-overlap baseline vs hybrid matcher.

Usage:  PYTHONPATH=src python -m matcher.ranking.evaluate
Candidates are ranked per job; Precision@5 (relevant = label >= 2) and NDCG@10 are averaged
over jobs. IDF is fitted on DEV resumes + job texts only, so the holdout stays untouched.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Callable

from matcher.ranking.baseline import keyword_overlap_score
from matcher.ranking.hybrid_matcher import HybridMatcher, JobSpec, RankingConfig
from matcher.ranking.metrics import ndcg_at_k, precision_at_k

DEFAULT_GOLDEN_DIR = Path(__file__).resolve().parents[3] / "data" / "golden" / "golden_v1"


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_golden(golden_dir: Path = DEFAULT_GOLDEN_DIR) -> dict:
    jobs = {j["job_id"]: j for j in _read(golden_dir / "jobs.jsonl")}
    data = {"jobs": jobs}
    for split in ("dev", "holdout"):
        labels = {r["pair_id"]: r for r in _read(golden_dir / f"labels_{split}.jsonl")}
        data[split] = [{**p, "label": labels[p["pair_id"]]["label"]} for p in _read(golden_dir / f"pairs_{split}.jsonl")]
    return data


def job_spec(job: dict) -> JobSpec:
    return JobSpec(title=job["title"], description=job["description"],
                   required_skills=job["required_skills"], preferred_skills=job["preferred_skills"],
                   min_years=job["min_years"])


def evaluate_split(pairs: list[dict], jobs: dict, scorer: Callable[[dict, dict], float]) -> dict[str, float]:
    by_job: dict[str, list[tuple[float, str, int]]] = defaultdict(list)
    for p in pairs:
        by_job[p["job_id"]].append((scorer(p, jobs[p["job_id"]]), p["pair_id"], p["label"]))
    p5, n10 = [], []
    for rows in by_job.values():
        rows.sort(key=lambda r: (-r[0], r[1]))  # deterministic tie-break
        labels = [r[2] for r in rows]
        p5.append(precision_at_k(labels, 5))
        n10.append(ndcg_at_k(labels, 10))
    return {"precision@5": mean(p5), "ndcg@10": mean(n10)}


def run(golden_dir: Path = DEFAULT_GOLDEN_DIR, mode: str = "hybrid") -> dict[str, dict[str, dict[str, float]]]:
    g = load_golden(golden_dir)
    jobs = g["jobs"]
    if mode == "deterministic_only":
        matcher = HybridMatcher(config=RankingConfig.load().deterministic())
    else:
        matcher = HybridMatcher().fit([p["resume_text"] for p in g["dev"]] +
                                      [job_spec(j).text for j in jobs.values()])

    def baseline(pair, job):
        return keyword_overlap_score(pair["resume_text"], job["title"] + ". " + job["description"])

    def hybrid(pair, job):
        return matcher.score(pair["resume_text"], job_spec(job), pair["years_exp"])["score"]

    return {name: {split: evaluate_split(g[split], jobs, fn) for split in ("dev", "holdout")}
            for name, fn in (("Baseline (keyword overlap)", baseline), ("Deterministic fallback" if mode == "deterministic_only" else "Hybrid matcher", hybrid))}


def markdown_table(results: dict) -> str:
    lines = ["| Model | Split | Precision@5 | NDCG@10 |", "|---|---|---|---|"]
    for model, splits in results.items():
        for split, m in splits.items():
            lines.append(f"| {model} | {split} | {m['precision@5']:.3f} | {m['ndcg@10']:.3f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN_DIR)
    ap.add_argument("--mode", choices=["hybrid", "deterministic_only"], default="hybrid")
    a = ap.parse_args()
    print(markdown_table(run(a.golden_dir, a.mode)))


if __name__ == "__main__":
    main()
