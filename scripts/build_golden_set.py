"""Build the frozen Golden Evaluation Set v1 (synthetic, seed=2026).

120 pairs = 12 jobs x (9|9|12) candidates; 4 role families; dev=72 / holdout=48 split by job
(each candidate appears in exactly one pair, so no job or candidate crosses the split).
Every label is produced by the written rubric (``rubric_label``) and the resume text is
verified against the structured skills with the Week 2 normalizer.

Run:  PYTHONPATH=src python scripts/build_golden_set.py
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from matcher.taxonomy.normalizer import CASE_SENSITIVE_FORMS, extract_skills, load_taxonomy  # noqa: E402

SEED = 2026
OUT = ROOT / "data" / "golden" / "golden_v1"
TAX = load_taxonomy()

DISPLAY = {
    "python": "Python", "fastapi": "FastAPI", "sql": "SQL", "git": "Git", "docker": "Docker",
    "pytest": "Pytest", "java": "Java", "spring-boot": "Spring Boot", "postgresql": "PostgreSQL",
    "rest-api": "REST API", "kafka": "Kafka", "nodejs": "Node.js", "express": "Express.js",
    "mongodb": "MongoDB", "redis": "Redis", "scikit-learn": "scikit-learn", "pytorch": "PyTorch",
    "mlflow": "MLflow", "nlp": "NLP", "huggingface": "Hugging Face", "llm": "LLM",
    "opencv": "OpenCV", "linux": "Linux", "react": "React", "typescript": "TypeScript",
    "css": "CSS", "html": "HTML", "jest": "Jest", "vue": "Vue.js", "javascript": "JavaScript",
    "angular": "Angular", "pandas": "pandas", "tableau": "Tableau", "power-bi": "Power BI",
    "airflow": "Airflow", "spark": "Apache Spark", "snowflake": "Snowflake", "etl": "ETL",
    "numpy": "NumPy", "matplotlib": "Matplotlib", "mysql": "MySQL", "php": "PHP",
    "laravel": "Laravel", "csharp": "C#", "dotnet": ".NET", "azure": "Azure", "django": "Django",
    "flask": "Flask", "kotlin": "Kotlin", "jquery": "jQuery", "sass": "Sass", "redux": "Redux",
    "webpack": "Webpack", "cpp": "C++", "bash": "Bash", "grpc": "gRPC",
}
LEVEL_NAMES = ["fresh", "junior", "mid", "senior", "staff"]
EXTRAS = ["git", "linux", "docker", "bash"]

W_ONE = {"java": ["java", "spring-boot", "mysql", "docker"],
         "php": ["php", "laravel", "mysql", "linux"],
         "net": ["csharp", "dotnet", "azure", "mysql"],
         "node": ["nodejs", "express", "mongodb", "redis"],
         "pyweb": ["python", "django", "mysql", "docker"],
         "ngfe": ["angular", "javascript", "sass", "jquery"],
         "reactfe": ["react", "typescript", "redux", "webpack"],
         "vuefe": ["vue", "javascript", "sass", "jquery"],
         "ngts": ["angular", "typescript", "sass", "jquery"],
         "reactjs": ["react", "javascript", "redux", "webpack"],
         "bi": ["tableau", "power-bi", "etl", "mysql"],
         "sys": ["cpp", "linux", "bash", "grpc"],
         "web": ["javascript", "react", "css", "html"]}


def J(job_id, family, title, generic, alts, level, min_years, req, pref, domain, adjacent, wrong):
    return dict(job_id=job_id, family=family, title=title, generic_title=generic, alt_titles=alts,
                level=level, min_years=min_years, required_skills=req, preferred_skills=pref,
                domain=domain, adjacent=adjacent, wrong_stacks=[W_ONE[w] for w in wrong])


JOBS = [
    J("gjob_01", "backend", "Junior Python Backend Engineer", "Backend Engineer", ["Software Engineer", "Backend Developer"],
      1, 0, ["python", "fastapi", "sql", "git"], ["docker", "pytest"], "scalable backend services and web APIs",
      ["pandas", "numpy", "matplotlib"], ["java", "php", "net"]),
    J("gjob_02", "backend", "Java Backend Developer", "Backend Engineer", ["Software Engineer", "Backend Developer"],
      2, 3, ["java", "spring-boot", "postgresql", "rest-api"], ["docker", "kafka"], "reliable backend services for payments",
      ["mysql", "docker", "kotlin"], ["pyweb", "node", "php"]),
    J("gjob_03", "backend", "Node.js Backend Developer", "Backend Engineer", ["Software Engineer", "Backend Developer"],
      2, 3, ["nodejs", "express", "mongodb", "rest-api"], ["docker", "redis"], "real time backend services",
      ["javascript", "html", "css"], ["java", "pyweb", "net"]),
    J("gjob_04", "aiml", "Junior AI Engineer", "AI Engineer", ["Data Scientist", "Software Engineer"],
      1, 1, ["python", "scikit-learn", "pytorch", "sql"], ["docker", "mlflow"], "predictive models and data products",
      ["pandas", "numpy", "matplotlib"], ["java", "web", "net"]),
    J("gjob_05", "aiml", "NLP Engineer", "AI Engineer", ["Data Scientist", "Software Engineer"],
      2, 3, ["python", "nlp", "pytorch", "huggingface"], ["llm", "docker"], "language understanding systems",
      ["pandas", "numpy", "scikit-learn"], ["java", "web", "bi"]),
    J("gjob_06", "aiml", "Junior Vision Engineer", "AI Engineer", ["Data Scientist", "Software Engineer"],
      1, 1, ["python", "opencv", "pytorch", "git"], ["docker", "linux"], "image analysis pipelines",
      ["numpy", "matplotlib", "pandas"], ["java", "web", "bi"]),
    J("gjob_07", "frontend", "Junior React Developer", "Frontend Developer", ["Web Developer", "Software Engineer"],
      1, 0, ["react", "typescript", "css", "html"], ["git", "jest"], "responsive user interfaces",
      ["javascript", "jquery", "sass"], ["ngfe", "net", "java"]),
    J("gjob_08", "frontend", "Vue Frontend Developer", "Frontend Developer", ["Web Developer", "Software Engineer"],
      2, 3, ["vue", "javascript", "css", "html"], ["typescript", "jest"], "interactive web dashboards",
      ["jquery", "sass", "git"], ["reactfe", "ngts", "net"]),
    J("gjob_09", "frontend", "Junior Angular Developer", "Frontend Developer", ["Web Developer", "Software Engineer"],
      1, 1, ["angular", "typescript", "html", "css"], ["git", "jest"], "enterprise web applications",
      ["javascript", "jquery", "sass"], ["reactjs", "vuefe", "pyweb"]),
    J("gjob_10", "data", "Junior Data Analyst", "Data Analyst", ["Business Analyst", "Reporting Analyst"],
      1, 0, ["sql", "pandas", "tableau", "python"], ["git", "power-bi"], "dashboards and reporting for business teams",
      ["mysql", "bash", "git"], ["java", "web", "sys"]),
    J("gjob_11", "data", "Data Engineer", "Data Engineer", ["Software Engineer", "Backend Developer"],
      2, 3, ["python", "sql", "airflow", "spark"], ["kafka", "snowflake"], "reliable batch and streaming data platforms",
      ["mysql", "bash", "git"], ["java", "web", "bi"]),
    J("gjob_12", "data", "Junior BI Analyst", "Data Analyst", ["Business Analyst", "Reporting Analyst"],
      1, 0, ["sql", "power-bi", "etl", "python"], ["tableau", "git"], "self service reporting and metrics",
      ["mysql", "bash", "git"], ["java", "web", "sys"]),
]

# per family: (L3, L2, L1, L0) counts for the three jobs (dev, dev, holdout)
PLAN = {"backend": [(2, 3, 2, 2), (2, 3, 2, 2), (2, 2, 3, 5)],
        "aiml":    [(2, 3, 2, 2), (2, 3, 2, 2), (2, 2, 3, 5)],
        "frontend": [(2, 2, 3, 2), (2, 2, 3, 2), (2, 3, 2, 5)],
        "data":    [(2, 2, 3, 2), (2, 2, 3, 2), (2, 3, 2, 5)]}


def level_from_years(y: float) -> int:
    return 0 if y < 1 else 1 if y < 3 else 2 if y < 6 else 3 if y < 10 else 4


def rubric_label(skills: set[str], job: dict, years: float, has_project: bool) -> int:
    """The written 0-3 rubric (see RUBRIC.md)."""
    req, pref = job["required_skills"], set(job["preferred_skills"])
    core = req[0]
    cov = len(skills & set(req)) / len(req)
    if core not in skills:
        label = 1 if cov >= 0.25 else 0
    elif cov == 1.0 and (skills & pref or has_project):
        label = 3
    elif cov >= 0.75:
        label = 2
    elif cov >= 0.25:
        label = 1
    else:
        label = 0
    gap = level_from_years(years) - job["level"]
    if gap <= -2:          # under-qualified by 2+ levels
        label = min(label, 1)
    elif gap >= 2:         # over-qualified by 2+ levels
        label = min(label, 2)
    return label


def render(rng: random.Random, canon: str) -> str:
    if rng.random() < 0.6:
        return DISPLAY[canon]
    pool = [a for a in TAX[canon] if a.lower() not in CASE_SENSITIVE_FORMS]
    return rng.choice(pool)


def extras(rng, req, n):
    pool = [s for s in EXTRAS if s not in req]
    return rng.sample(pool, min(n, len(pool)))


def build_profile(rng, job, target, variant):
    req, pref = job["required_skills"], job["preferred_skills"]
    core, others = req[0], req[1:]
    wrong, adj = rng.choice(job["wrong_stacks"]), job["adjacent"]
    mid = job["level"] >= 2
    min_y = int(job["min_years"])
    p = dict(project=False, hard=False, buzz=False, title="generic")

    def y_ok():  # within one level of the job
        return min_y + rng.randint(0, 3) if mid else rng.randint(1, 4)

    if target == 3:
        p["skills"] = list(req) + rng.sample(pref, rng.randint(1, 2)) + extras(rng, req, rng.randint(0, 2))
        p["years"], p["project"] = y_ok(), True
    elif target == 2:
        if variant == "cap_over":
            p["skills"], p["years"], p["project"] = list(req) + rng.sample(pref, 1), rng.randint(8, 12), True
        elif variant == "sparse":
            p["skills"], p["years"] = [core] + rng.sample(others, 2), 0
        else:
            p["skills"] = [core] + rng.sample(others, 2) + rng.sample(pref, rng.randint(0, 1)) + extras(rng, req, rng.randint(0, 2))
            p["years"] = y_ok()
    elif target == 1:
        p["years"] = rng.randint(1, 6) if mid else rng.randint(0, 4)
        if variant == "cap_under":
            p["skills"], p["years"], p["project"] = list(req) + rng.sample(pref, 1), 0, True
        elif variant == "sparse_a":
            p["skills"], p["years"] = [core, adj[0]], 0
        elif variant == "sparse_b":
            p["skills"], p["years"], p["hard"] = [rng.choice(others), wrong[0]], 0, True
        elif variant == "b":
            p["skills"] = rng.sample(others, rng.randint(1, 2)) + rng.sample(wrong, 2)
            p["hard"] = True
        else:  # "a": core present, thin coverage, adjacent skills
            p["skills"] = [core] + rng.sample(others, rng.randint(0, 1)) + rng.sample(adj, 2)
    else:
        p["years"] = rng.randint(2, 5)
        if variant == "hard":
            p["skills"], p["hard"], p["buzz"] = rng.sample(wrong, rng.randint(3, 4)), True, rng.random() < 0.5
        elif variant == "hard_sparse":
            p["skills"], p["years"], p["hard"] = rng.sample(wrong, 2), 0, True
        else:  # plain
            p["skills"], p["years"], p["title"] = [], 0, "plain"
    return p


FILL_V = ["Collaborated on", "Documented", "Reviewed", "Planned", "Presented", "Coordinated",
          "Mentored teammates on", "Improved"]
FILL_O = ["weekly delivery plans", "onboarding guides", "customer feedback", "quarterly goals",
          "team processes", "release checklists", "incident follow ups", "design discussions"]
FILL_C = ["across several teams", "for a growing team", "with clear ownership",
          "during busy periods", "for new colleagues"]


def filler(rng):
    sents = {f"{v} {o} {c}." for v in FILL_V for o in FILL_O for c in FILL_C}
    sents = sorted(sents)
    rng.shuffle(sents)
    out, words = [], 0
    for s in sents:
        out.append(s)
        words += len(s.split())
        if words > 430:
            break
    return " ".join(out)


def make_resume(rng, job, p, long_resume):
    years = p["years"]
    if p["title"] == "plain":
        title = "Marketing Coordinator"
    elif p["hard"]:
        title = job["generic_title"]
    else:
        title = job["generic_title"] if rng.random() < 0.6 else rng.choice(job["alt_titles"])
    head = (f"Recent graduate seeking a {title} role." if years == 0
            else f"{title} with {years} years of experience.")
    parts = [head]
    if p["skills"]:
        parts.append("Skills: " + ", ".join(render(rng, s) for s in p["skills"]) + ".")
    else:
        parts.append("Interested in moving into technology.")
    if p["project"]:
        parts.append(f"Shipped and deployed a production project built with {DISPLAY[job['required_skills'][0]]}.")
    if p["buzz"]:
        parts.append(f"Passionate about building {job['domain']} and delivering high quality solutions.")
    if long_resume:
        parts.append(filler(rng))
    return " ".join(parts)


def job_description(job):
    req = ", ".join(DISPLAY[s] for s in job["required_skills"])
    pref = ", ".join(DISPLAY[s] for s in job["preferred_skills"])
    return (f"We are hiring a {job['generic_title']} to build {job['domain']}. "
            f"You will own {job['domain']} end to end. Required skills: {req}. "
            f"Nice to have: {pref}. Minimum experience: {job['min_years']} years.")


def variants_for(job, target, n):
    mid = job["level"] >= 2
    if target == 3:
        seq = ["std"] * n
    elif target == 2:
        seq = (["std"] * n) if mid else (["cap_over", "sparse", "std", "std"])[:n]
    elif target == 1:
        seq = (["cap_under", "b", "a", "b"] if mid else ["sparse_a", "b", "sparse_b", "a"])[:n]
    else:
        seq = (["hard", "hard_sparse", "hard", "hard_sparse", "plain"])[:n]
    return seq


def main():
    rng = random.Random(SEED)
    jobs_out, rows = [], []
    cid = 0
    for fam in ("backend", "aiml", "frontend", "data"):
        fam_jobs = [j for j in JOBS if j["family"] == fam]
        for jdx, (job, counts) in enumerate(zip(fam_jobs, PLAN[fam])):
            split = "holdout" if jdx == 2 else "dev"
            for w in job["wrong_stacks"]:
                assert not set(w) & set(job["required_skills"]), (job["job_id"], w)
            job["description"] = job_description(job)
            assert set(extract_skills(job["title"] + ". " + job["description"])["canonical_skills"]) == \
                set(job["required_skills"]) | set(job["preferred_skills"]), job["job_id"]
            jobs_out.append({k: job[k] for k in ("job_id", "family", "title", "level", "min_years",
                                                 "required_skills", "preferred_skills", "description")} | {"split": split})
            job_rows = []
            for target, n in zip((3, 2, 1, 0), counts):
                for variant in variants_for(job, target, n):
                    p = build_profile(rng, job, target, variant)
                    long_resume = rng.random() < 0.40
                    text = make_resume(rng, job, p, long_resume)
                    got = set(extract_skills(text)["canonical_skills"])
                    assert got == set(p["skills"]), (job["job_id"], variant, got, p["skills"])
                    label = rubric_label(set(p["skills"]), job, p["years"], p["project"])
                    assert label == target, (job["job_id"], variant, label, target)
                    words = len(text.split())
                    cid += 1
                    job_rows.append(dict(
                        split=split, job_id=job["job_id"], candidate_id=f"gcand_{cid:03d}",
                        resume_text=text, years_exp=p["years"], label=label,
                        slices=dict(family=fam, fresh_grad=p["years"] == 0,
                                    sparse=p["years"] == 0 and len(p["skills"]) <= 3,
                                    resume_length="short" if words < 150 else "long" if words > 400 else "medium",
                                    hard_negative=p["hard"],
                                    seniority_gap=abs(level_from_years(p["years"]) - job["level"]))))
            rng.shuffle(job_rows)
            rows.extend(job_rows)

    for i, r in enumerate(rows, 1):
        r["pair_id"] = f"gpair_{i:03d}"

    OUT.mkdir(parents=True, exist_ok=True)

    def dump(name, items):
        with open(OUT / name, "w", encoding="utf-8", newline="\n") as f:
            for it in items:
                f.write(json.dumps(it, sort_keys=True, ensure_ascii=False) + "\n")

    dump("jobs.jsonl", jobs_out)
    for split in ("dev", "holdout"):
        part = [r for r in rows if r["split"] == split]
        dump(f"pairs_{split}.jsonl", [{k: r[k] for k in ("pair_id", "job_id", "candidate_id", "resume_text", "years_exp")} for r in part])
        dump(f"labels_{split}.jsonl", [{"pair_id": r["pair_id"], "label": r["label"], "slices": r["slices"]} for r in part])
    (OUT / "RUBRIC.md").write_text(RUBRIC, encoding="utf-8")
    names = ["jobs.jsonl", "pairs_dev.jsonl", "pairs_holdout.jsonl", "labels_dev.jsonl", "labels_holdout.jsonl", "RUBRIC.md"]
    (OUT / "MANIFEST.sha256").write_text(
        "".join(f"{hashlib.sha256((OUT / n).read_bytes()).hexdigest()}  {n}\n" for n in names), encoding="utf-8")

    from collections import Counter
    lab = Counter(r["label"] for r in rows)
    print("pairs", len(rows), "labels", dict(sorted(lab.items())), "dev", sum(r["split"] == "dev" for r in rows))
    print("hard_neg", sum(r["slices"]["hard_negative"] for r in rows),
          "fresh", sum(r["slices"]["fresh_grad"] for r in rows),
          "sparse", sum(r["slices"]["sparse"] for r in rows),
          "short", sum(r["slices"]["resume_length"] == "short" for r in rows),
          "long", sum(r["slices"]["resume_length"] == "long" for r in rows),
          "gap2+", sum(r["slices"]["seniority_gap"] >= 2 for r in rows))


RUBRIC = """# Golden Set v1 labeling rubric (0-3)

Core stack = first required skill. Coverage = share of required skills held (canonical, via taxonomy).

1. Core stack absent -> label 1 if coverage >= 25%, else 0.
2. Core present and coverage 100% and (>=1 preferred skill OR a deployed project) -> 3.
3. Core present and coverage >= 75% -> 2.
4. Core present and coverage 25-74% -> 1; below 25% -> 0.
5. Seniority cap: under-qualified by 2+ levels -> at most 1; over-qualified by 2+ levels -> at most 2.
6. Torn between two labels -> choose the lower one.
Never used: university, city, gender, name, or job title match alone.
Levels by years: fresh <1, junior 1-2, mid 3-5, senior 6-9, staff 10+.
"""

if __name__ == "__main__":
    main()
