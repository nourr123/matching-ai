"""Le système doit savoir dire « aucun prestataire » au lieu de proposer n'importe qui."""

from __future__ import annotations

import pytest

from conftest import KHEZAMA, FakeLLMClient, intent_json


def test_veterinarian_returns_nothing_with_llm(make_service):
    text = "Je cherche un vétérinaire pour mon chat"
    result = make_service(FakeLLMClient({text: intent_json(None, ["vétérinaire"], confiance=0.95)})).match(text, *KHEZAMA)
    assert result["statut"] == "aucun_prestataire"
    assert result["recommandations"] == []


def test_low_confidence_returns_nothing(make_service):
    text = "j'ai un petit souci"
    result = make_service(FakeLLMClient({text: intent_json("Plomberie", confiance=0.2)})).match(text, *KHEZAMA)
    assert result["statut"] == "aucun_prestataire"


def test_invented_category_from_llm_is_ignored(make_service):
    """Si le LLM invente une catégorie absente des données, elle est rejetée."""
    text = "Je cherche un vétérinaire"
    result = make_service(FakeLLMClient({text: intent_json("Vétérinaire", confiance=0.99)})).match(text, *KHEZAMA)
    assert result["statut"] == "aucun_prestataire"
    assert result["comprehension"]["category"] is None


def test_category_with_different_spelling_is_mapped_to_catalog(make_service):
    text = "coupure de courant"
    result = make_service(FakeLLMClient({text: intent_json("electricite")})).match(text, *KHEZAMA)
    assert result["comprehension"]["category"] == "Électricité"


@pytest.mark.parametrize("text", [
    "Je cherche un vétérinaire pour mon chat",
    "j'ai mal aux dents, besoin d'un dentiste",
    "nheb tbib",
    "je veux commander une pizza",
    "garder mon chien pendant les vacances",
    "bonjour",
])
def test_out_of_catalog_requests_in_fallback_mode(make_service, text):
    result = make_service().match(text, *KHEZAMA)
    assert result["mode"] == "secours"
    assert result["statut"] == "aucun_prestataire", result["comprehension"]
    assert result["recommandations"] == []
