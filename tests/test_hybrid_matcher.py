import json
import random

import pytest

from matcher.ranking.hybrid_matcher import HybridMatcher, JobSpec, RankingConfig

JOB = JobSpec(
    title="Junior Backend Engineer",
    description="Build backend services with Python, FastAPI, SQL and Docker. Nice to have Pytest and Redis.",
    required_skills=["python", "fastapi", "sql", "docker"],
    preferred_skills=["pytest", "redis"],
    min_years=1,
)


@pytest.fixture(scope="module")
def matcher():
    return HybridMatcher().fit([JOB.text, "Data analyst with Tableau and Excel", "Frontend developer using React"])


# ---- config ------------------------------------------------------------------
def test_default_config_weights_match_spec():
    w = RankingConfig.load().weights
    assert w == {"mandatory_skill_coverage": 0.55, "preferred_skill_coverage": 0.20,
                 "text_similarity_cosine": 0.15, "experience_alignment": 0.10}
    assert sum(w.values()) == pytest.approx(1.0)


def test_config_with_bad_weights_is_rejected(tmp_path):
    cfg = json.loads(open("config/ranking_config.json").read())
    cfg["weights"]["experience_alignment"] = 0.5
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        RankingConfig.load(p)


# ---- mandatory-skill cap -----------------------------------------------------
def test_cap_applies_below_half_mandatory_coverage(matcher):
    # 1 of 4 required skills but both preferred skills and a resume copied from the job post:
    # uncapped this would be 13.75 + 20 + 15 + 10 = 58.75
    r = matcher.score(JOB.text, JOB, years_exp=5, candidate_skills=["python", "pytest", "redis"])
    assert r["components"]["mandatory_coverage"] == 0.25
    assert r["capped"] is True
    assert r["score"] == 55.0
    assert r["breakdown"]["mandatory_cap_adjustment"] == pytest.approx(-3.75, abs=0.01)


def test_cap_never_exceeds_55_even_with_perfect_other_signals(matcher):
    r = matcher.score(JOB.text, JOB, years_exp=10, candidate_skills=["python", "pytest", "redis"])
    assert r["score"] <= 55.0


def test_no_cap_at_exactly_half_coverage(matcher):
    r = matcher.score(JOB.text, JOB, years_exp=5, candidate_skills=["python", "sql", "pytest", "redis"])
    assert r["components"]["mandatory_coverage"] == 0.5
    assert r["capped"] is False
    assert r["score"] > 55.0


def test_low_score_below_cap_is_untouched(matcher):
    r = matcher.score("", JOB, years_exp=0, candidate_skills=["python"])
    assert r["capped"] is False
    assert r["score"] < 55.0


# ---- score bounds -------------------------------------------------------------
def test_scores_stay_within_0_and_100_over_many_random_inputs(matcher):
    rng = random.Random(0)
    pool = ["python", "fastapi", "sql", "docker", "pytest", "redis", "java", "react", "nonsense"]
    for _ in range(200):
        skills = rng.sample(pool, rng.randint(0, len(pool)))
        years = rng.choice([None, 0, 0.5, 1, 3, 40])
        text = rng.choice(["", JOB.text, "  ", "Skills: " + ", ".join(skills)])
        s = matcher.score(text, JOB, years, candidate_skills=skills)["score"]
        assert 0.0 <= s <= 100.0


def test_perfect_candidate_scores_high_and_is_not_capped(matcher):
    r = matcher.score(JOB.text + " Python FastAPI SQL Docker Pytest Redis", JOB, 3)
    assert r["missing_required"] == [] and r["capped"] is False
    assert 85.0 <= r["score"] <= 100.0


def test_empty_resume_scores_low_but_valid(matcher):
    r = matcher.score("", JOB, 0)
    assert 0.0 <= r["score"] < 55.0 and r["matched_required"] == []


# ---- explainability payload --------------------------------------------------
def test_matched_and_missing_are_sorted_and_complementary(matcher):
    r = matcher.score("x", JOB, 2, candidate_skills=[" SQL ", "Python", "python", "FastAPI"])
    assert r["matched_required"] == ["fastapi", "python", "sql"]
    assert r["missing_required"] == ["docker"]
    assert r["missing_preferred"] == ["pytest", "redis"]


def test_skills_are_extracted_from_resume_text_when_not_given(matcher):
    r = matcher.score("Built APIs with python3, sklearn and Postgres.", JOB, 2)
    assert r["matched_required"] == ["python"]


def test_breakdown_sums_to_score(matcher):
    for skills in (["python"], ["python", "fastapi", "sql", "docker"]):
        r = matcher.score(JOB.text, JOB, 1, candidate_skills=skills)
        assert sum(r["breakdown"].values()) == pytest.approx(r["score"], abs=0.05)


def test_component_contributions_use_config_weights(matcher):
    r = matcher.score("", JOB, years_exp=1, candidate_skills=["python", "fastapi", "sql", "docker", "pytest", "redis"])
    assert r["breakdown"]["mandatory_skills"] == 55.0
    assert r["breakdown"]["preferred_skills"] == 20.0
    assert r["breakdown"]["experience"] == 10.0


# ---- edge cases ---------------------------------------------------------------
def test_empty_required_and_preferred_do_not_divide_by_zero(matcher):
    job = JobSpec("Any", "Any role", [], [])
    r = matcher.score("hello", job, 1)
    assert r["components"]["mandatory_coverage"] == 1.0
    assert 0.0 <= r["score"] <= 100.0


@pytest.mark.parametrize("years,min_years,expected", [
    (None, 3, 1.0), (0, 0, 1.0), (1.5, 3, 0.5), (3, 3, 1.0), (20, 3, 1.0), (0, 2, 0.0)])
def test_experience_alignment(years, min_years, expected):
    assert HybridMatcher.experience_alignment(years, min_years) == expected


def test_unfitted_matcher_still_works():
    r = HybridMatcher().score("Python, FastAPI, SQL, Docker developer", JOB, 2)
    assert 0.0 <= r["score"] <= 100.0


def test_same_input_gives_identical_output(matcher):
    a = matcher.score("Python and SQL developer", JOB, 2)
    b = matcher.score("Python and SQL developer", JOB, 2)
    assert a == b
