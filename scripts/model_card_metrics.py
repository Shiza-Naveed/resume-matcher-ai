"""Every number quoted in MODEL_CARD.md, computed from the Golden Set.   PYTHONPATH=src python scripts/model_card_metrics.py"""
from __future__ import annotations

import logging

from matcher.ranking.evaluate import job_spec, load_golden, run
from matcher.ranking.hybrid_matcher import HybridMatcher, JobSpec
from matcher.safety.fairness import evaluate_fairness

THRESHOLD = 60.0  # shortlist cut-off used for the slice and fairness audits
CITIES = ["Lahore", "Karachi", "Quetta", "Peshawar"]
NAMES = {"female": ["Ayesha Khan", "Fatima Noor", "Sana Malik", "Zainab Rauf"],
         "male": ["Ali Raza", "Bilal Ahmed", "Hamza Qureshi", "Usman Tariq"]}


def main():
    logging.disable(logging.CRITICAL)
    g = load_golden()
    jobs = {jid: job_spec(j) for jid, j in g["jobs"].items()}
    m = HybridMatcher().fit([p["resume_text"] for p in g["dev"]] + [t.text for t in jobs.values()])
    labels = {}
    for split in ("dev", "holdout"):
        import json
        from matcher.ranking.evaluate import DEFAULT_GOLDEN_DIR
        for line in (DEFAULT_GOLDEN_DIR / f"labels_{split}.jsonl").read_text().splitlines():
            r = json.loads(line); labels[r["pair_id"]] = r["slices"]
    pairs = sorted(g["dev"] + g["holdout"], key=lambda p: p["pair_id"])
    scored = [(p, m.score(p["resume_text"], jobs[p["job_id"]], p["years_exp"])["score"], labels[p["pair_id"]]) for p in pairs]

    print("== ranking metrics (per-job, mean over jobs)")
    for mode in ("hybrid", "deterministic_only"):
        for model, splits in run(mode=mode).items():
            if model.startswith("Baseline") and mode == "deterministic_only":
                continue
            print(f"{model:28}", {s: {k: round(v, 3) for k, v in x.items()} for s, x in splits.items()})

    print(f"\n== slices at shortlist threshold {THRESHOLD:.0f} (relevant = label >= 2)")
    slices = {"all pairs": lambda s: True, "fresh grad (0 yrs)": lambda s: s["fresh_grad"],
              "sparse fresh grad (<=3 skills)": lambda s: s["sparse"], "short resume (<150 words)": lambda s: s["resume_length"] == "short",
              "long resume (>400 words)": lambda s: s["resume_length"] == "long", "hard negatives": lambda s: s["hard_negative"],
              "seniority gap >= 2 levels": lambda s: s["seniority_gap"] >= 2}
    slices.update({f"family: {f}": (lambda s, f=f: s["family"] == f) for f in ("backend", "aiml", "frontend", "data")})
    print(f"{'slice':34}{'n':>4}{'relevant':>9}{'recall':>8}{'false-shortlist':>17}")
    for name, pred in slices.items():
        rows = [(sc, p, sl) for p, sc, sl in scored if pred(sl)]
        lab = {p["pair_id"]: None for _, p, _ in rows}
        label_of = {}
        for split in ("dev", "holdout"):
            for p in g[split]:
                label_of[p["pair_id"]] = p["label"]
        rel = [sc for sc, p, _ in rows if label_of[p["pair_id"]] >= 2]
        non = [sc for sc, p, _ in rows if label_of[p["pair_id"]] <= 1]
        rec = sum(s >= THRESHOLD for s in rel) / len(rel) if rel else float("nan")
        fsr = sum(s >= THRESHOLD for s in non) / len(non) if non else float("nan")
        print(f"{name:34}{len(rows):>4}{len(rel):>9}{rec:>8.2f}{fsr:>17.2f}")

    print("\n== fairness: counterfactual cohort (8 groups x 24 identical resumes)")
    recs = []
    for city in CITIES:
        for gender, names in NAMES.items():
            for i, (p, _, _) in enumerate(scored[:24]):
                text = f"{names[i % len(names)]}, {city}. {p['resume_text']}"
                recs.append({"group": f"{city}/{gender}", "score": m.score(text, jobs[p["job_id"]], p["years_exp"])["score"]})
    out = evaluate_fairness(recs, THRESHOLD)
    print("impact_ratio", out["impact_ratio"], "passes_four_fifths", out["passes_four_fifths"], "groups", len(out["selection_rates"]),
          "rate", sorted(set(out["selection_rates"].values())))

    print("\n== unlisted-skill effect (job needs 4 skills, candidate truly has all 4, one is not in the taxonomy)")
    base = JobSpec("Junior AI Engineer", "Build LLM agents.", ["python", "fastapi", "sql", "docker"], [], 1)
    listed = m.score("Skills: Python, FastAPI, SQL, Docker.", base, 2)
    unl = JobSpec("Junior AI Engineer", "Build LLM agents.", ["python", "fastapi", "sql", "langgraph"], [], 1)
    unlisted = m.score("Skills: Python, FastAPI, SQL, LangGraph.", unl, 2)
    print("all four listed in taxonomy:", listed["score"], listed["missing_required"], "| one unlisted (langgraph):", unlisted["score"], unlisted["missing_required"])


if __name__ == "__main__":
    main()
