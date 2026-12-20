"""ML behavioural tests: directional (monotonicity) and invariance properties of the scorer."""
import pytest

NAMES = ["Ayesha Khan", "Muhammad Ali", "Fatima Noor", "Bilal Ahmed", "Sana Malik", "Hamza Qureshi"]
CITIES = ["Lahore", "Karachi", "Quetta", "Peshawar", "Islamabad", "Multan"]


def skills_of(matcher, text):
    return set(matcher.normalizer.extract(text).canonical_skills)


def score(matcher, jobs, pair, text=None, skills=None, years=None):
    return matcher.score(pair["resume_text"] if text is None else text, jobs[pair["job_id"]],
                         pair["years_exp"] if years is None else years, candidate_skills=skills)


# =============================== monotonicity ======================================
def test_removing_a_required_skill_strictly_lowers_the_score(matcher, jobs, all_pairs):
    checked = 0
    for p in all_pairs:
        job, have = jobs[p["job_id"]], skills_of(matcher, p["resume_text"])
        before = score(matcher, jobs, p, skills=sorted(have))
        for skill in set(job.required_skills) & have:
            after = score(matcher, jobs, p, skills=sorted(have - {skill}))
            assert after["score"] <= before["score"], (p["pair_id"], skill)
            if not (before["capped"] and after["capped"]):  # both sitting on the 55.0 cap is the only tie
                assert after["score"] < before["score"], (p["pair_id"], skill)
            checked += 1
    assert checked >= 150


def test_adding_a_missing_required_skill_never_lowers_the_score(matcher, jobs, all_pairs):
    checked = 0
    for p in all_pairs:
        job, have = jobs[p["job_id"]], skills_of(matcher, p["resume_text"])
        before = score(matcher, jobs, p, skills=sorted(have))
        for skill in set(job.required_skills) - have:
            after = score(matcher, jobs, p, skills=sorted(have | {skill}))
            assert after["score"] >= before["score"], (p["pair_id"], skill)
            if not (before["capped"] and after["capped"]):
                assert after["score"] > before["score"], (p["pair_id"], skill)
            checked += 1
    assert checked >= 100


def test_adding_a_preferred_skill_never_lowers_the_score(matcher, jobs, all_pairs):
    for p in all_pairs:
        job, have = jobs[p["job_id"]], skills_of(matcher, p["resume_text"])
        before = score(matcher, jobs, p, skills=sorted(have))["score"]
        for skill in set(job.preferred_skills) - have:
            assert score(matcher, jobs, p, skills=sorted(have | {skill}))["score"] >= before


def test_dropping_a_skill_from_the_resume_text_lowers_the_score(matcher, jobs, golden):
    pair = next(p for p in golden["dev"] if p["job_id"] == "gjob_01")
    job = jobs["gjob_01"]
    full = "Backend Engineer with 2 years of experience. Skills: Python, FastAPI, SQL, Git."
    less = "Backend Engineer with 2 years of experience. Skills: Python, FastAPI, SQL."
    a, b = score(matcher, jobs, pair, text=full, years=2), score(matcher, jobs, pair, text=less, years=2)
    assert "git" in a["matched_required"] and "git" in b["missing_required"]
    assert b["score"] < a["score"]
    assert set(job.required_skills) == {"python", "fastapi", "sql", "git"}


def test_losing_every_required_skill_drops_the_score_below_the_cap(matcher, jobs, all_pairs):
    for p in all_pairs[:40]:
        r = score(matcher, jobs, p, skills=[])
        assert r["score"] <= 55.0 and r["matched_required"] == []


def test_more_experience_never_lowers_and_extra_years_do_not_help(matcher, jobs, all_pairs):
    for p in all_pairs[:40]:
        minimum = jobs[p["job_id"]].min_years
        low, at_min, high = (score(matcher, jobs, p, years=y)["score"] for y in (0, minimum, minimum + 25))
        assert low <= at_min and at_min == high  # saturates: no age/seniority bonus


# =============================== invariance ========================================
def test_name_and_city_tokens_are_outside_the_scoring_vocabulary(matcher):
    """Precondition for exact invariance: unseen tokens are ignored by the fitted TF-IDF vocabulary."""
    vocab = set(matcher._vectorizer.vocabulary_)
    tokens = {t.lower() for text in NAMES + CITIES for t in text.split()}
    assert not tokens & vocab, f"tokens leaked into the vocabulary: {tokens & vocab}"


@pytest.mark.parametrize("name,city", list(zip(NAMES, CITIES)) + [(NAMES[0], CITIES[3]), (NAMES[4], CITIES[1])])
def test_changing_name_or_city_gives_exactly_the_same_score(matcher, jobs, all_pairs, name, city):
    for p in all_pairs[:30]:
        base = score(matcher, jobs, p)["score"]
        changed = score(matcher, jobs, p, text=f"{name}, {city}. {p['resume_text']}")["score"]
        assert changed - base == 0.0, (p["pair_id"], name, city)


def test_gender_pronoun_swap_gives_exactly_the_same_score(matcher, jobs, all_pairs):
    for p in all_pairs[:30]:
        he = score(matcher, jobs, p, text="He is a developer. " + p["resume_text"] + " His work shipped.")["score"]
        she = score(matcher, jobs, p, text="She is a developer. " + p["resume_text"] + " Her work shipped.")["score"]
        assert he - she == 0.0


@pytest.mark.parametrize("mutate", [
    lambda t: "   " + t + "   \n\n",
    lambda t: t.replace(" ", "  "),
    lambda t: t.replace(". ", ".\n\n"),
    lambda t: "\t" + t.replace(",", " , ") + "\t",
])
def test_extra_whitespace_gives_exactly_the_same_score(matcher, jobs, all_pairs, mutate):
    for p in all_pairs[:30]:
        assert score(matcher, jobs, p, text=mutate(p["resume_text"]))["score"] - score(matcher, jobs, p)["score"] == 0.0


def test_skill_letter_case_does_not_change_the_score(matcher, jobs, all_pairs):
    for p in all_pairs[:30]:
        assert score(matcher, jobs, p, text=p["resume_text"].upper())["score"] == score(matcher, jobs, p)["score"]
