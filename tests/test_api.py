from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

FORM = {
    "age": 41,
    "hours_week": 50,
    "education": "Masters|14",
    "occupation": "Exec-managerial",
    "marital_status": "Married-civ-spouse",
    "workclass": "Private",
    "capital_gain": 0,
    "capital_loss": 0,
}


def test_home_page_has_the_form():
    response = client.get("/")
    assert response.status_code == 200
    assert 'action="/predict"' in response.text
    assert "Exec-managerial" in response.text


def test_predict_returns_a_probability():
    response = client.post("/predict", data=FORM)
    assert response.status_code == 200
    assert "chance of earning more than 50K" in response.text
    assert "%" in response.text


def test_health_reports_the_model():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
