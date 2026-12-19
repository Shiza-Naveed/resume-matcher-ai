import pytest
from fastapi.testclient import TestClient

from matcher.api.main import app
from matcher.api.settings import SETTINGS

PAYLOAD = {
    "candidate_resume": "BSCS grad skilled in Python, SQL, FastAPI, Git and building small REST services.",
    "candidate_years_exp": 1.5,
    "job_title": "Junior AI Engineer",
    "required_skills": ["python", "fastapi", "sql", "docker"],
    "preferred_skills": ["pytest", "redis"],
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the lifespan startup once
        yield c


def post(client, **overrides):
    return client.post("/api/v1/match", json={**PAYLOAD, **overrides})


# ---- health / lifespan --------------------------------------------------------
def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "hybrid-v1.0"}


def test_model_is_loaded_once_and_reused(client):
    before = client.app.state.matcher
    post(client)
    post(client)
    assert client.app.state.matcher is before and before is not None


# ---- happy path -----------------------------------------------------------------
def test_valid_match_returns_full_contract(client):
    r = post(client)
    assert r.status_code == 200
    body = r.json()
    assert body["matched_required"] == ["fastapi", "python", "sql"]
    assert body["missing_required"] == ["docker"]
    assert body["missing_preferred"] == ["pytest", "redis"]
    assert 0.0 <= body["score"] <= 100.0
    assert body["model_version"] == "hybrid-v1.0"
    assert isinstance(body["latency_ms"], float) and body["latency_ms"] >= 0
    assert body["request_id"].startswith("req_")
    assert r.headers["x-request-id"] == body["request_id"]
    assert set(body["breakdown"]) >= {"mandatory_skills", "preferred_skills", "text_similarity", "experience"}


def test_all_required_skills_present_means_none_missing(client):
    r = post(client, required_skills=["python", "sql"])
    assert r.json()["missing_required"] == []


def test_missing_all_required_skills_is_capped_at_55(client):
    r = post(client, candidate_resume="Marketing coordinator with strong communication.",
             required_skills=["java", "spring-boot"], preferred_skills=[])
    body = r.json()
    assert body["matched_required"] == [] and body["missing_required"] == ["java", "spring-boot"]
    assert body["score"] <= 55.0


def test_messy_skill_strings_are_normalized(client):
    r = post(client, candidate_resume="I use python3 and FastAPI", required_skills=[" Python ", "FASTAPI"])
    assert r.json()["matched_required"] == ["fastapi", "python"]


def test_integer_years_are_accepted(client):
    assert post(client, candidate_years_exp=2).status_code == 200


def test_same_payload_gives_same_score(client):
    assert post(client).json()["score"] == post(client).json()["score"]


# ---- request id ---------------------------------------------------------------
def test_client_supplied_request_id_is_echoed(client):
    r = client.post("/api/v1/match", json=PAYLOAD, headers={"X-Request-ID": "trace-123"})
    assert r.json()["request_id"] == "trace-123" and r.headers["x-request-id"] == "trace-123"


def test_unsafe_request_id_is_replaced(client):
    r = client.post("/api/v1/match", json=PAYLOAD, headers={"X-Request-ID": "bad id with spaces"})
    assert r.json()["request_id"].startswith("req_")


# ---- 422 validation -------------------------------------------------------------
def _without(key):
    return {k: v for k, v in PAYLOAD.items() if k != key}


@pytest.mark.parametrize("payload", [
    _without("candidate_resume"),
    _without("job_title"),
    _without("required_skills"),
    _without("candidate_years_exp"),
    {**PAYLOAD, "required_skills": []},
    {**PAYLOAD, "candidate_years_exp": "1.5"},
    {**PAYLOAD, "candidate_years_exp": -1},
    {**PAYLOAD, "candidate_years_exp": 99},
    {**PAYLOAD, "candidate_resume": ""},
    {**PAYLOAD, "candidate_resume": "   \n  "},
    {**PAYLOAD, "job_title": "  "},
    {**PAYLOAD, "required_skills": ["python", "   "]},
    {**PAYLOAD, "required_skills": "python"},
    {**PAYLOAD, "required_skills": [1, 2]},
    {**PAYLOAD, "unexpected_field": 1},
])
def test_invalid_payloads_return_422(client, payload):
    r = client.post("/api/v1/match", json=payload)
    assert r.status_code == 422
    assert "detail" in r.json()


def test_malformed_json_returns_422(client):
    r = client.post("/api/v1/match", content=b'{"candidate_resume": ', headers={"content-type": "application/json"})
    assert r.status_code == 422


# ---- oversized inputs -------------------------------------------------------------
def test_more_than_100_required_skills_is_rejected(client):
    assert post(client, required_skills=[f"skill{i}" for i in range(SETTINGS.max_skills + 1)]).status_code == 422


def test_more_than_100_preferred_skills_is_rejected(client):
    assert post(client, preferred_skills=[f"skill{i}" for i in range(SETTINGS.max_skills + 1)]).status_code == 422


def test_exactly_100_skills_is_accepted(client):
    r = post(client, required_skills=[f"skill{i}" for i in range(SETTINGS.max_skills)])
    assert r.status_code == 200


def test_resume_over_50kb_is_rejected(client):
    assert post(client, candidate_resume="python " * 8000).status_code == 422  # 56,000 bytes


def test_resume_exactly_at_limit_is_accepted(client):
    assert post(client, candidate_resume="a" * SETTINGS.max_text_bytes).status_code == 200


def test_multibyte_resume_is_measured_in_bytes(client):
    # 20,000 chars x 3 bytes = 60,000 bytes > 51,200 although under 51,200 characters
    assert post(client, candidate_resume="€" * 20000).status_code == 422


def test_skill_longer_than_limit_is_rejected(client):
    assert post(client, required_skills=["x" * (SETTINGS.max_skill_chars + 1)]).status_code == 422


def test_huge_body_is_rejected_with_413_before_parsing(client):
    r = client.post("/api/v1/match", content=b"x" * (SETTINGS.max_body_bytes + 1),
                    headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_control_characters_in_resume_are_sanitized(client):
    assert post(client, candidate_resume="python\x00\x07 and sql").json()["matched_required"] == ["python", "sql"]


# ---- OpenAPI ---------------------------------------------------------------------
def test_openapi_documents_both_routes(client):
    spec = client.get("/openapi.json").json()
    assert "/api/v1/match" in spec["paths"] and "/healthz" in spec["paths"]
    assert "422" in spec["paths"]["/api/v1/match"]["post"]["responses"]
    assert client.get("/docs").status_code == 200


# ---- settings ----------------------------------------------------------------------
@pytest.mark.parametrize("title,expected", [("Junior AI Engineer", 1), ("Senior Backend Engineer", 5),
                                            ("Backend Engineer", 0), ("Staff Senior Engineer", 8)])
def test_title_seniority_inference(title, expected):
    assert SETTINGS.infer_min_years(title) == expected
