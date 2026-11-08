"""
test_eta_app.py  -  pytest suite for partA/eta_app.py

Run from the submission root:   pytest partA -q
"""
import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so "import eta_app" works from any folder
import eta_app  # noqa: E402

URL = "/v1/models/eta:predict"


def good_row(**changes):
    """A valid delivery. Pass keyword arguments to change single fields."""
    row = {"distance_km": 12.5, "n_stops": 4, "hour": 10, "weekday": 2,
           "traffic_index": 0.3, "rain": 0, "weight_kg": 5.0}
    row.update(changes)
    return row


@pytest.fixture
def client():
    return TestClient(eta_app.app)


# ---------------- valid requests ----------------
def test_valid_single_request(client):
    r = client.post(URL, json={"instances": [good_row()]})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == eta_app.MODEL_VERSION
    assert len(body["predictions"]) == 1
    value = body["predictions"][0]
    assert isinstance(value, float)
    assert value == round(value, 1)          # rounded to one decimal


def test_batch_order_preserved(client):
    rows = [good_row(distance_km=d) for d in (2, 80, 15, 140, 40)]
    r = client.post(URL, json={"instances": rows})
    assert r.status_code == 200
    # compare against calling the model directly, row by row in the same order
    expected = [round(float(v), 1) for v in eta_app.model.predict(pd.DataFrame(rows)[eta_app.FEATURES])]
    assert r.json()["predictions"] == expected
    # reversing the input must reverse the output
    r2 = client.post(URL, json={"instances": rows[::-1]})
    assert r2.json()["predictions"] == expected[::-1]


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": eta_app.MODEL_VERSION}


# ---------------- three (and more) kinds of invalid input ----------------
def test_out_of_range_value(client):
    r = client.post(URL, json={"instances": [good_row(hour=24)]})
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_failed"
    assert any(d["field"] == "instances.0.hour" for d in body["details"])


def test_missing_field(client):
    row = good_row()
    del row["traffic_index"]
    r = client.post(URL, json={"instances": [row]})
    assert r.status_code == 422
    assert any("traffic_index" in d["field"] for d in r.json()["details"])


def test_wrong_type(client):
    r = client.post(URL, json={"instances": [good_row(distance_km="far away")]})
    assert r.status_code == 422
    assert any("distance_km" in d["field"] for d in r.json()["details"])


@pytest.mark.parametrize("field, value", [("rain", 2), ("weight_kg", 0), ("traffic_index", 1.01),
                                          ("distance_km", 0.05), ("n_stops", 61), ("weekday", 7)])
def test_range_edges_rejected(client, field, value):
    r = client.post(URL, json={"instances": [good_row(**{field: value})]})
    assert r.status_code == 422


def test_malformed_json(client):
    r = client.post(URL, content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert r.json()["error"] == "validation_failed"


# ---------------- cross-field rule ----------------
def test_infeasible_rejected(client):
    r = client.post(URL, json={"instances": [good_row(distance_km=151, n_stops=21)]})
    assert r.status_code == 422
    assert "infeasible" in r.text


def test_feasible_boundary_accepted(client):
    # exactly 150 km and exactly 20 stops is still allowed (the rule uses strict ">")
    r = client.post(URL, json={"instances": [good_row(distance_km=150, n_stops=20)]})
    assert r.status_code == 200


# ---------------- batch size limits ----------------
def test_empty_batch_rejected(client):
    r = client.post(URL, json={"instances": []})
    assert r.status_code == 422


def test_batch_of_500_accepted_and_501_rejected(client):
    assert client.post(URL, json={"instances": [good_row()] * 500}).status_code == 200
    assert client.post(URL, json={"instances": [good_row()] * 501}).status_code == 422


# ---------------- request id ----------------
def test_request_id_echoed(client):
    r = client.post(URL, json={"instances": [good_row()]}, headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"
    assert r.json()["request_id"] == "abc-123"


def test_request_id_generated(client):
    r = client.post(URL, json={"instances": [good_row()]})
    rid = r.headers["X-Request-ID"]
    uuid.UUID(rid)                             # raises if it is not a valid UUID
    assert r.json()["request_id"] == rid


def test_request_id_in_error(client):
    r = client.post(URL, json={"instances": [good_row(hour=99)]}, headers={"X-Request-ID": "err-7"})
    assert r.status_code == 422
    assert r.headers["X-Request-ID"] == "err-7"
    assert r.json()["request_id"] == "err-7"
    # also generated when the client sends none
    r2 = client.post(URL, json={"instances": []})
    assert r2.json()["request_id"] == r2.headers["X-Request-ID"]


# ---------------- metrics ----------------
def test_metrics_output(client):
    client.post(URL, json={"instances": [good_row()]})
    client.post(URL, json={"instances": [good_row(hour=30)]})
    text = client.get("/metrics").text
    assert 'eta_requests_total{path="/v1/models/eta:predict",status="200"}' in text
    assert 'eta_requests_total{path="/v1/models/eta:predict",status="422"}' in text
    assert 'eta_request_latency_seconds_bucket{le="+Inf"}' in text
    assert text.count("eta_request_latency_seconds_bucket{") >= 5
    assert "eta_request_latency_seconds_sum" in text
    assert "eta_request_latency_seconds_count" in text
    # scraping /metrics many times must not create a /metrics series
    client.get("/metrics")
    assert 'path="/metrics"' not in client.get("/metrics").text


def test_metrics_counter_increases(client):
    def count_200():
        for line in client.get("/metrics").text.splitlines():
            if line.startswith('eta_requests_total{path="/v1/models/eta:predict",status="200"}'):
                return float(line.split()[-1])
        return 0.0
    before = count_200()
    client.post(URL, json={"instances": [good_row()]})
    assert count_200() == before + 1


# ---------------- generic 500 ----------------
class BrokenModel:
    def predict(self, rows):
        raise RuntimeError("secret internal detail: weights file corrupt")


def test_inference_error_gives_generic_500(client, monkeypatch):
    monkeypatch.setattr(eta_app, "model", BrokenModel())
    r = client.post(URL, json={"instances": [good_row()]}, headers={"X-Request-ID": "boom-1"})
    assert r.status_code == 500
    assert "secret" not in r.text and "RuntimeError" not in r.text   # no internals leaked
    assert r.headers["X-Request-ID"] == "boom-1"
    assert r.json()["request_id"] == "boom-1"
