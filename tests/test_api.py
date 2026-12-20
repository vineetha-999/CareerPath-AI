from fastapi.testclient import TestClient
from backend.main import app

GOOD = {"cgpa": 8.5, "internships": 2, "projects": 4, "communication": 8, "certifications": 2}

def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is True

def test_predict_returns_probability():
    with TestClient(app) as client:
        body = client.post("/predict", json=GOOD).json()
        assert 0 <= body["probability"] <= 1
        assert body["model_version"] == "1.0.0"

def test_strong_student_scores_higher_than_weak():
    weak = {"cgpa": 5.5, "internships": 0, "projects": 0, "communication": 4, "certifications": 0}
    with TestClient(app) as client:
        strong_p = client.post("/predict", json=GOOD).json()["probability"]
        weak_p = client.post("/predict", json=weak).json()["probability"]
        assert strong_p > weak_p

def test_invalid_cgpa_is_rejected():
    with TestClient(app) as client:
        r = client.post("/predict", json={**GOOD, "cgpa": 12})
        assert r.status_code == 422
