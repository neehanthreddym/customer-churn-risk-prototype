import pytest
from fastapi.testclient import TestClient

from src.data import RAW_CSV, load_raw
from src.scoring import ARTIFACT_PATH, load_artifact
from src.splits import PRIMARY_RAW

pytestmark = pytest.mark.skipif(not (ARTIFACT_PATH.exists() and RAW_CSV.exists()),
                                reason="model file missing: run python src/train_day3.py --no-test")


def payload(row) -> dict:
    return {c.lower().replace(" ", "_"): int(row[c]) for c in PRIMARY_RAW}


@pytest.fixture(scope="module")
def client():
    from src.api import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def rows():
    return load_raw().iloc[[0, 1, 2, 10, 100]]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_version": "1.0.0"}


def test_valid_prediction_and_range(client, rows):
    threshold = load_artifact()["metadata"]["operating_rule"]["threshold"]
    for _, row in rows.iterrows():
        r = client.post("/predict", json=payload(row))
        assert r.status_code == 200, r.text
        body = r.json()
        assert 0.0 <= body["churn_score"] <= 1.0
        assert body["predicted_label"] == int(body["churn_score"] >= threshold)
        assert body["operating_threshold"] == threshold and body["model_version"] == "1.0.0"


def test_preprocessing_consistency(client, rows):
    art = load_artifact()
    direct = art["model"].predict_proba(rows[PRIMARY_RAW])[:, 1]
    via_api = [client.post("/predict", json=payload(row)).json()["churn_score"] for _, row in rows.iterrows()]
    assert via_api == pytest.approx(list(direct), abs=1e-12)


@pytest.mark.parametrize("change", [
    {"age_group": 9}, {"complains": 2}, {"tariff_plan": 0}, {"charge_amount": 11}, {"seconds_of_use": -1},
    {"seconds_of_use": "100"}, {"frequency_of_use": 1.5}, {"call_failure": None},
    {"status": 1}, {"customer_value": 10}, {"age": 30},
])
def test_invalid_input_rejected(client, rows, change):
    r = client.post("/predict", json={**payload(rows.iloc[0]), **change})
    assert r.status_code == 422


def test_missing_field_and_bad_body(client, rows):
    body = payload(rows.iloc[0]); body.pop("complains")
    assert client.post("/predict", json=body).status_code == 422
    assert client.post("/predict", content=b"not json", headers={"content-type": "application/json"}).status_code == 422
