from __future__ import annotations

from fastapi.testclient import TestClient

from app import api
from conftest import FakeLLMClient, intent_json

TEXT = "il y a de l'eau partout dans ma cuisine"


def test_match_endpoint(monkeypatch, make_service):
    service = make_service(FakeLLMClient({TEXT: intent_json("Plomberie", ["fuite"])}))
    monkeypatch.setattr(api, "default_service", lambda: service)
    client = TestClient(api.app)

    response = client.post("/match", json={"texte": TEXT, "lat": 35.846, "lng": 10.606})
    assert response.status_code == 200
    body = response.json()
    assert body["recommandations"][0]["id"] == "P02"
    assert "explication" in body["recommandations"][0]


def test_match_endpoint_validates_input():
    client = TestClient(api.app)
    assert client.post("/match", json={"texte": "", "lat": 35.8, "lng": 10.6}).status_code == 422
    assert client.post("/match", json={"texte": "fuite", "lat": 120, "lng": 10.6}).status_code == 422
