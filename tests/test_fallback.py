"""Mode secours (sans LLM) : vraie compréhension locale testée sur des demandes INÉDITES
(aucune ne figure dans requests.csv), pour vérifier qu'on ne dépend pas des 10 exemples."""

from __future__ import annotations

import pytest

from conftest import KHEZAMA

UNSEEN_REQUESTS = [
    ("mon lavabo est bouché", "Plomberie"),
    ("el robinet ysayel", "Plomberie"),                                  # darija
    ("plombié urgent fuite chauffe eau", "Plomberie"),                   # faute de frappe
    ("les toilettes débordent", "Plomberie"),                            # sans nom du métier
    ("il y a de l'eau partout dans ma cuisine", "Plomberie"),           # sans nom du métier
    ("le disjoncteur saute tout le temps", "Électricité"),
    ("nheb n7ot lampe fil salon", "Électricité"),                        # darija
    ("klima ma3adech tberred", "Climatisation"),                         # darija
    ("mon climatisseur est en panne", "Climatisation"),                  # faute de frappe
    ("ma voiture ne démarre plus, batterie à plat", "Mécanique auto"),
    ("le frigo ne fait plus de froid", "Électroménager"),
    ("nheb dahhen ydhen el bit", "Peinture"),                            # darija
    ("prof d'anglais pour ma fille", "Cours particuliers"),
    ("tailler les haies de mon jardin", "Jardinage"),
    ("nheb n7awel dar jdida", "Déménagement"),                           # darija (exemple de l'énoncé)
    ("le wifi ne marche pas", "Informatique"),
]


@pytest.mark.parametrize("text, expected_category", UNSEEN_REQUESTS)
def test_fallback_understands_unseen_requests(make_service, text, expected_category):
    result = make_service().engine.match(text, *KHEZAMA)
    assert result.intent.source == "secours"
    assert result.intent.category == expected_category
    assert result.status == "ok"
    assert all(r.provider.categorie == expected_category for r in result.recommendations[:1])


def test_fallback_is_flagged_as_degraded(make_service):
    result = make_service().match("fuite d'eau", *KHEZAMA)
    assert result["mode"] == "secours"
    assert any("moins performant" in w for w in result["avertissements"])
