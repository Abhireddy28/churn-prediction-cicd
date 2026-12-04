from fastapi.testclient import TestClient
from app import MODEL_VERSION, app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["version"] == MODEL_VERSION


def test_predict_endpoint_high_risk():
    payload = {
        "tenure_months": 12,
        "monthly_charges_inr": 1500.0,
        "total_charges_inr": 18000.0,
        "contract_type": "Month-to-month",
        "internet_service": "Fiber",
        "phone_service": "Yes",
        "tech_support": "No",
        "streaming_service": "Yes",
        "payment_method": "Electronic check",
        "support_calls_last_90_days": 3,
        "late_payments_last_6_months": 2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in ["Churn", "Not Churn"]
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["model_version"] == MODEL_VERSION


def test_predict_endpoint_unlabeled_sample():
    payload = {
        "tenure_months": 44,
        "monthly_charges_inr": 1224.17,
        "total_charges_inr": 59757.62,
        "contract_type": "Two year",
        "internet_service": "Fiber",
        "phone_service": "Yes",
        "tech_support": "No",
        "streaming_service": "No",
        "payment_method": "Credit card",
        "support_calls_last_90_days": 1,
        "late_payments_last_6_months": 1,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in ["Churn", "Not Churn"]
    assert 0.0 <= body["confidence"] <= 1.0
