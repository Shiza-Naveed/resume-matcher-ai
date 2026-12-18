import json

import pytest

from matcher.data_gen import SKILL_VARIANTS
from matcher.taxonomy.normalizer import (DEFAULT_TAXONOMY_PATH, SkillNormalizer,
                                         extract_skills, load_taxonomy, normalize_skill)


def skills(text):
    return extract_skills(text)["canonical_skills"]


# ---- taxonomy file ---------------------------------------------------------
def test_taxonomy_size_requirements():
    tax = load_taxonomy()
    assert len(tax) >= 60
    assert sum(len(a) for a in tax.values()) >= 80


def test_taxonomy_has_no_alias_conflicts_and_is_valid_json():
    json.loads(DEFAULT_TAXONOMY_PATH.read_text(encoding="utf-8"))
    load_taxonomy()  # raises on duplicate aliases


def test_conflicting_taxonomy_is_rejected(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"a": ["x"], "b": ["X"]}))
    with pytest.raises(ValueError):
        load_taxonomy(p)


# ---- punctuation skills ----------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("Strong C++ background", "cpp"),
    ("Built services in C#", "csharp"),
    ("Experience with .NET", "dotnet"),
    ("Backend in Node.js", "nodejs"),
    ("Frontend with Vue.js", "vue"),
])
def test_punctuation_skills_match(text, expected):
    assert expected in skills(text)


def test_messy_resume_equals_job_description():
    resume = "NodeJS, Vue 3, C++, sklearn"
    jd = "Node.js, Vue.js, C++, scikit-learn"
    expected = ["cpp", "nodejs", "scikit-learn", "vue"]
    assert skills(resume) == skills(jd) == expected


def test_sentence_ending_period_still_matches():
    assert skills("I mostly write Python.") == ["python"]
    assert skills("Stack: Node.js.") == ["nodejs"]


def test_cpp_does_not_also_match_c():
    assert skills("C++") == ["cpp"]
    assert skills("C/C++") == ["c", "cpp"]


# ---- false-positive traps --------------------------------------------------
def test_google_sheets_and_good_leadership_never_match_go():
    assert skills("Google Sheets & good leadership") == []
    assert skills("Google Analytics and good teamwork") == []


def test_go_matches_only_as_the_language():
    assert skills("Proficient in Go and Python") == ["go", "python"]
    assert skills("Backend in golang") == ["go"]
    assert skills("I like to go home and Go-to-market plans") == []


def test_r_does_not_match_react_or_research():
    assert skills("React developer doing research") == ["react"]
    assert skills("Statistics in R, plotting") == ["r"]
    assert skills("R&D department") == []


def test_java_vs_javascript_and_nosql_vs_sql():
    assert skills("JavaScript") == ["javascript"]
    assert skills("Java") == ["java"]
    assert skills("NoSQL stores") == []


def test_rust_not_inside_trust_and_net_not_inside_internet():
    assert skills("Built trust and internet reach") == []
    assert skills("Wrote Rust daily") == ["rust"]


def test_aspnet_matches_once_as_dotnet():
    r = extract_skills("ASP.NET services")
    assert r["canonical_skills"] == ["dotnet"]


def test_longest_match_wins():
    assert skills("React Native apps") == ["react-native"]


# ---- duplicates, casing, whitespace ----------------------------------------
def test_duplicates_collapse_and_output_is_sorted():
    r = extract_skills("python, PYTHON, Python3, py and docker, Docker")
    assert r["canonical_skills"] == ["docker", "python"]
    assert r["canonical_skills"] == sorted(set(r["canonical_skills"]))
    assert len(r["matched_aliases"]) == len(set(r["matched_aliases"]))


def test_multiword_alias_tolerates_odd_whitespace():
    assert skills("scikit   learn and\nscikit-learn") == ["scikit-learn"]


def test_matched_aliases_keep_raw_surface_form():
    assert extract_skills("NodeJS")["matched_aliases"] == ["NodeJS"]


# ---- empty / invalid input -------------------------------------------------
@pytest.mark.parametrize("text", ["", "   ", "\n\t", None])
def test_empty_inputs_return_empty_result(text):
    assert extract_skills(text) == {"canonical_skills": [], "matched_aliases": []}


def test_non_string_input_raises_type_error():
    with pytest.raises(TypeError):
        extract_skills(42)


def test_text_with_no_skills():
    assert skills("Excellent communicator and team player") == []


# ---- determinism & single-skill API ----------------------------------------
def test_same_input_same_output():
    t = "C#, .NET, Postgres, k8s, Vue3, Go"
    assert extract_skills(t) == extract_skills(t)


def test_fresh_normalizer_matches_default():
    t = "Python, SQL and Docker"
    assert SkillNormalizer().extract(t).to_dict() == extract_skills(t)


def test_normalize_skill_exact_lookup():
    assert normalize_skill(" Postgres ") == "postgresql"
    assert normalize_skill("sci-kit  learn") == "scikit-learn"
    assert normalize_skill("COBOL") is None
    assert normalize_skill(None) is None


def test_week1_generator_variants_all_normalize_consistently():
    for group, variants in SKILL_VARIANTS.items():
        found = {normalize_skill(v) for v in variants if v.strip().lower() != "node"}
        assert None not in found, (group, found)
        assert len(found) == 1, (group, found)
