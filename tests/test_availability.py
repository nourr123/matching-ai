"""Un prestataire indisponible n'est jamais recommandé (ni en n°1, ni ailleurs)."""

from __future__ import annotations

from dataclasses import replace

from conftest import SAHLOUL, FakeLLMClient, intent_json

PLUMBING = intent_json("Plomberie", ["fuite", "chauffe-eau", "urgence"])


def test_unavailable_provider_is_never_recommended_even_next_door(make_service):
    # P03 (plombier urgence, indisponible) est à quelques mètres du client de Sahloul.
    text = "urgence chauffe-eau gaz"
    result = make_service(FakeLLMClient({text: PLUMBING})).engine.match(text, *SAHLOUL)
    ids = [r.provider.id for r in result.recommendations]
    assert "P03" not in ids
    assert result.top1_id != "P03"
    assert all(r.provider.disponible for r in result.recommendations)


def test_unavailable_provider_is_reported_separately(make_service):
    text = "urgence chauffe-eau gaz"
    result = make_service(FakeLLMClient({text: PLUMBING})).match(text, *SAHLOUL)
    assert [r["id"] for r in result["indisponibles_pertinents"]] == ["P03"]


def test_status_when_every_relevant_provider_is_unavailable(providers, settings):
    from app.service import build_service

    only_unavailable = [replace(p, disponible=False) if p.categorie == "Plomberie" else p for p in providers]
    text = "fuite"
    service = build_service(settings=settings, llm=FakeLLMClient({text: PLUMBING}), providers=only_unavailable)
    result = service.engine.match(text, *SAHLOUL)
    assert result.status == "aucun_disponible"
    assert result.recommendations == []
    assert len(result.unavailable) == 4
