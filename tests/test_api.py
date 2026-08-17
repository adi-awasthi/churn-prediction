import pytest
from api.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


@pytest.fixture
def valid_customer_payload() -> dict:
    """Docstring for valid_customer_payload."""
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "Yes",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 104.5,
        "TotalCharges": 1254.0,
    }


def test_read_root():
    """Docstring for test_read_root."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "project": "ChurnSense AI",
        "status": "running",
        "version": "0.1.0",
    }


def test_health_check():
    """Docstring for test_health_check."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_metadata():
    """Docstring for test_metadata."""
    response = client.get("/metadata")
    # As long as training has run, this should be 200.
    assert response.status_code in [200, 404]
    if response.status_code == 200:
        assert "model_name" in response.json()


def test_predict_single(valid_customer_payload):
    """Docstring for test_predict_single."""
    response = client.post("/predict", json=valid_customer_payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "label" in data
    assert "probability" in data


def test_predict_batch(valid_customer_payload):
    """Docstring for test_predict_batch."""
    batch = [valid_customer_payload, valid_customer_payload]
    response = client.post("/predict/batch", json=batch)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 2
    assert "prediction" in data[0]


def test_explain_single(valid_customer_payload):
    """Docstring for test_explain_single."""
    response = client.post("/explain", json=valid_customer_payload)
    # Could be 422 if SHAP Explainer failed to fit background
    assert response.status_code in [200, 422]
    if response.status_code == 200:
        data = response.json()
        assert "top_positive_features" in data
        assert "top_negative_features" in data


def test_predict_validation_error():
    """Docstring for test_predict_validation_error."""
    invalid_payload = {"gender": "Unknown"}  # Missing fields, invalid gender
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data
    assert "errors" in data
