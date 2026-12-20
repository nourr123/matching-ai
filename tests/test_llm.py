"""Partie B et robustesse LLM : explications sans invention, appel groupé, pannes Groq, cache, mesures."""

from __future__ import annotations

import json
from types import SimpleNamespace

import groq
import httpx
import pytest

from app.llm_client import GroqLLMClient, JsonFileCache, LLMError, parse_json_object
from conftest import KHEZAMA, FakeLLMClient, intent_json

TEXT = "il y a de l'eau partout dans ma cuisine"
PLUMBING = intent_json("Plomberie", ["fuite", "eau"], reformulation="Fuite d'eau dans la cuisine")


# ---------- Explications (partie B) ----------

def test_explanations_use_one_batched_call(make_service):
    llm = FakeLLMClient({TEXT: PLUMBING})
    result = make_service(llm).recommend(TEXT, *KHEZAMA)
    assert len(llm.calls) == 2  # 1 compréhension + 1 seul appel pour toutes les explications
    assert all(r["source_explication"] == "llm" for r in result["recommandations"])
    assert result["mesures_llm"]["explications"]["total_tokens"] == 120


def test_llm_receives_only_computed_distance_and_rating(make_service):
    llm = FakeLLMClient({TEXT: PLUMBING})
    result = make_service(llm).recommend(TEXT, *KHEZAMA)
    payload = json.loads(llm.calls[1][1])["prestataires"]
    p02 = next(p for p in payload if p["id"] == "P02")
    assert p02["distance"] == "280 m"
    assert p02["note"] == "4,9/5"
    assert set(p02) == {"id", "categorie", "description", "quartier", "distance", "note", "disponible"}
    assert [p["id"] for p in payload] == [r["id"] for r in result["recommandations"]]


def test_invented_number_is_rejected(make_service):
    def explain(payload):
        out = [{"id": p["id"], "phrase": f"Plombier à {p['distance']}, noté {p['note']}."} for p in payload]
        out[0]["phrase"] = "Plombier avec 15 ans d'expérience, noté 4,9/5."  # invention
        return {"explications": out}

    result = make_service(FakeLLMClient({TEXT: PLUMBING}, explain=explain)).recommend(TEXT, *KHEZAMA)
    first, others = result["recommandations"][0], result["recommandations"][1:]
    assert first["source_explication"] == "secours"
    assert "15" not in first["explication"]
    assert all(r["source_explication"] == "llm" for r in others)


def test_wrong_neighbourhood_is_rejected(make_service):
    def explain(payload):
        return {"explications": [{"id": p["id"], "phrase": "Plombier installé à Monastir."} for p in payload]}

    result = make_service(FakeLLMClient({TEXT: PLUMBING}, explain=explain)).recommend(TEXT, *KHEZAMA)
    assert all(r["source_explication"] == "secours" for r in result["recommandations"])


def test_missing_or_unknown_ids_are_handled(make_service):
    def explain(payload):
        return {"explications": [{"id": "P99", "phrase": "Inventé."}]}

    result = make_service(FakeLLMClient({TEXT: PLUMBING}, explain=explain)).recommend(TEXT, *KHEZAMA)
    assert all(r["source_explication"] == "secours" for r in result["recommandations"])
    assert all("Inventé" not in r["explication"] for r in result["recommandations"])


def test_match_does_not_generate_explanations(make_service):
    llm = FakeLLMClient({TEXT: PLUMBING})
    make_service(llm).match(TEXT, *KHEZAMA)
    assert len(llm.calls) == 1


# ---------- Panne de Groq ----------

def test_groq_failure_falls_back_and_is_reported(make_service):
    result = make_service(FakeLLMClient(fail=True)).recommend(TEXT, *KHEZAMA)
    assert result["mode"] == "secours"
    assert result["statut"] == "ok"
    assert result["recommandations"][0]["categorie"] == "Plomberie"
    assert all(r["source_explication"] == "secours" for r in result["recommandations"])
    assert any("LLM indisponible" in w for w in result["avertissements"])
    assert any("Génération LLM échouée" in w for w in result["avertissements"])


def _fake_groq_client(create):
    client = GroqLLMClient(api_key="gsk_test_fake", model="openai/gpt-oss-20b", max_retries=0)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client


@pytest.mark.parametrize("error", [
    groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com")),
    groq.APITimeoutError(request=httpx.Request("POST", "https://api.groq.com")),
])
def test_groq_sdk_errors_become_llm_error(error):
    def create(**_):
        raise error

    with pytest.raises(LLMError):
        _fake_groq_client(create).complete_json("system", "user")


def test_groq_client_reads_usage_and_sends_json_mode():
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        usage = SimpleNamespace(prompt_tokens=300, completion_tokens=50, total_tokens=350,
                                completion_tokens_details=SimpleNamespace(reasoning_tokens=30))
        message = SimpleNamespace(content='{"categorie": "Plomberie"}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    response = _fake_groq_client(create).complete_json("system", "user")
    assert response.content == {"categorie": "Plomberie"}
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (300, 50, 350)
    assert response.usage.reasoning_tokens == 30
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["reasoning_effort"] == "low"


def test_cache_avoids_second_call(tmp_path):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15, completion_tokens_details=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"a": 1}'))], usage=usage)

    client = _fake_groq_client(create)
    client.cache = JsonFileCache(tmp_path / "cache.json")
    first = client.complete_json("s", "u")
    second = client.complete_json("s", "u")
    assert len(calls) == 1
    assert first.usage.cached is False and second.usage.cached is True
    assert second.content == {"a": 1}
    # le cache est persisté sur disque et relu par une nouvelle instance
    assert JsonFileCache(tmp_path / "cache.json").get(JsonFileCache.make_key("openai/gpt-oss-20b", "s", "u", "0.0"))


def test_parse_json_object_tolerates_surrounding_text():
    assert parse_json_object('Voici : {"x": 1} fin') == {"x": 1}
    with pytest.raises(LLMError):
        parse_json_object("pas de json")
    with pytest.raises(LLMError):
        parse_json_object("[1, 2]")
