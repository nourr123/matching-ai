"""Scénarios de matching avec un LLM simulé (vérifie le pipeline : catégorie -> filtrage -> score -> rang)."""

from __future__ import annotations

import pytest

from conftest import KALAA_KEBIRA, KHEZAMA, MONASTIR, MSAKEN, SAHLOUL, FakeLLMClient, intent_json

PLUMBING = intent_json("Plomberie", ["fuite", "eau", "plombier"], reformulation="Fuite d'eau, besoin d'un plombier")

SCENARIOS = [
    # (texte, position, JSON renvoyé par le LLM simulé, top-1 attendu)
    ("J'ai une fuite d'eau sous l'évier", KHEZAMA, PLUMBING, "P02"),                               # 1. plomberie FR
    ("nheb sabbek fi msaken, 3andi mochkla fil robinet", MSAKEN,
     intent_json("Plomberie", ["robinet", "plombier"]), "P04"),                                      # 2. plomberie darija
    ("plombié urjent fuitte", KHEZAMA, PLUMBING, "P02"),                                              # 3. fautes de frappe
    ("3andi fuite fil cuisine, nheb sabbek", KHEZAMA, PLUMBING, "P02"),                              # 4. mélange FR/darija
    ("il y a de l'eau partout dans ma cuisine", KHEZAMA, PLUMBING, "P02"),                           # 5. sans nom du métier
    ("Coupure de courant dans toute la maison", KALAA_KEBIRA,
     intent_json("Électricité", ["panne", "courant"]), "P06"),                                       # 6. électricité
    ("Mon climatiseur ne refroidit plus", SAHLOUL, intent_json("Climatisation", ["climatiseur"]), "P08"),  # 7. clim
    ("el klimatizeur mta3i ma3adech yekhdem", MONASTIR, intent_json("Climatisation", ["climatiseur"]), "P09"),
]


@pytest.mark.parametrize("text, position, llm_json, expected", SCENARIOS)
def test_top1_for_understood_request(make_service, text, position, llm_json, expected):
    service = make_service(FakeLLMClient({text: llm_json}))
    result = service.engine.match(text, *position)
    assert result.status == "ok"
    assert result.intent.source == "llm"
    assert result.top1_id == expected


def test_results_are_sorted_by_score_and_contain_required_fields(make_service):
    text = "fuite d'eau"
    result = make_service(FakeLLMClient({text: PLUMBING})).match(text, *KHEZAMA)
    recs = result["recommandations"]
    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    for rec in recs:
        assert {"id", "categorie", "description", "quartier", "disponible", "note", "distance_km", "score"} <= rec.keys()
        assert 0 <= rec["score"] <= 100


def test_never_pads_results_with_unrelated_providers(make_service):
    """Il n'y a que 3 plombiers disponibles : on en renvoie 3, pas 5."""
    text = "fuite d'eau"
    result = make_service(FakeLLMClient({text: PLUMBING})).match(text, *KHEZAMA)
    assert len(result["recommandations"]) == 3
    assert {r["categorie"] for r in result["recommandations"]} == {"Plomberie"}


def test_at_most_five_results(make_service, providers):
    text = "n'importe quoi"
    every_category = intent_json("Plomberie", secondaires=["Électricité", "Climatisation"])
    result = make_service(FakeLLMClient({text: every_category})).match(text, *KHEZAMA)
    assert len(result["recommandations"]) == 5


def test_secondary_category_ranks_below_main_category_nearby(make_service):
    text = "aide aux devoirs pour mon fils"
    llm_json = intent_json("Cours particuliers", ["devoirs"], secondaires=["Garde d’enfants"])
    result = make_service(FakeLLMClient({text: llm_json})).engine.match(text, *SAHLOUL)
    assert result.top1_id == "P16"
    assert "P26" in [r.provider.id for r in result.recommendations]


def test_closer_provider_wins_when_relevance_and_rating_are_equal(providers, settings):
    from app.models import Intent
    from app.scoring import compute_score

    intent = Intent(category="Plomberie", confidence=0.9, in_catalog=True)
    p02 = next(p for p in providers if p.id == "P02")
    near = compute_score(p02, intent, set(), 0.5, settings.weights, settings.distance_half_km)
    far = compute_score(p02, intent, set(), 10.0, settings.weights, settings.distance_half_km)
    assert near.final > far.final


@pytest.mark.parametrize("bad_text", ["", "   "])
def test_empty_text_is_rejected(make_service, bad_text):
    with pytest.raises(ValueError):
        make_service().match(bad_text, *KHEZAMA)


def test_invalid_coordinates_are_rejected(make_service):
    with pytest.raises(ValueError):
        make_service().match("fuite", 200, 10)
