import hashlib
from datetime import datetime
from pathlib import Path

from matcher.data_gen import (N_CANDIDATES, N_JOBS, N_OUTCOMES,
                              generate_dataset, write_dataset)


def test_same_seed_is_identical():
    assert generate_dataset(seed=42) == generate_dataset(seed=42)


def test_different_seed_differs():
    assert generate_dataset(seed=42) != generate_dataset(seed=7)


def test_files_are_byte_identical(tmp_path: Path):
    write_dataset(tmp_path / "a", seed=42)
    write_dataset(tmp_path / "b", seed=42)
    for name in ("candidates", "jobs", "outcomes"):
        h = lambda d: hashlib.sha256((tmp_path / d / f"{name}.jsonl").read_bytes()).hexdigest()
        assert h("a") == h("b")


def test_row_counts():
    d = generate_dataset(seed=42)
    assert (len(d["candidates"]), len(d["jobs"]), len(d["outcomes"])) == (
        N_CANDIDATES, N_JOBS, N_OUTCOMES) == (300, 60, 1200)


def test_schema_and_referential_integrity():
    d = generate_dataset(seed=42)
    cids = {c["candidate_id"] for c in d["candidates"]}
    jids = {j["job_id"] for j in d["jobs"]}
    assert set(d["candidates"][0]) == {"candidate_id", "city", "years_exp", "raw_skills", "resume_text"}
    assert set(d["jobs"][0]) == {"job_id", "title", "required_skills", "preferred_skills", "created_at"}
    assert set(d["outcomes"][0]) == {"candidate_id", "job_id", "applied_at", "shortlisted"}
    assert all(o["candidate_id"] in cids and o["job_id"] in jids for o in d["outcomes"])
    assert {o["shortlisted"] for o in d["outcomes"]} == {0, 1}


def test_timestamps_span_six_months_and_follow_job_creation():
    d = generate_dataset(seed=42)
    jobs = {j["job_id"]: j["created_at"] for j in d["jobs"]}
    ts = [datetime.fromisoformat(o["applied_at"].rstrip("Z")) for o in d["outcomes"]]
    assert min(ts).month == 1 and max(ts).month == 6
    assert all(o["applied_at"] >= jobs[o["job_id"]] for o in d["outcomes"])


def test_realistic_messiness():
    d = generate_dataset(seed=42)
    skills = [s for c in d["candidates"] for s in c["raw_skills"]]
    assert any(s != s.strip() for s in skills)            # stray whitespace
    assert {"Node.js", "NodeJS"} <= set(skills)           # aliases
    assert {"Python", "python"} <= {s.strip() for s in skills}  # mixed casing
    assert any(c["years_exp"] == 0 for c in d["candidates"])    # fresh grads
    assert any(len(c["raw_skills"]) <= 2 for c in d["candidates"])  # sparse
