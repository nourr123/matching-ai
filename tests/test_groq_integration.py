"""Test d'intégration RÉEL avec Groq. Désactivé par défaut (consomme des tokens).

Activation (PowerShell) :  $env:RUN_GROQ_INTEGRATION = "1"; python -m pytest tests/test_groq_integration.py -v
Nécessite GROQ_API_KEY dans l'environnement ou dans .env.
"""

from __future__ import annotations

import os

import pytest

from app.config import load_settings
from app.service import build_service

settings = load_settings()
pytestmark = pytest.mark.skipif(
    os.getenv("RUN_GROQ_INTEGRATION") != "1" or not settings.llm_enabled,
    reason="Test réel Groq désactivé (RUN_GROQ_INTEGRATION=1 et GROQ_API_KEY requis).",
)


@pytest.fixture(scope="module")
def service():
    return build_service(settings=settings)


@pytest.mark.parametrize("text, category", [
    ("il y a de l'eau partout dans ma cuisine", "Plomberie"),
    ("nheb trisien bech ybadel prise w dhaw", "Électricité"),
    ("el klimatizeur mta3i ma3adech yekhdem", "Climatisation"),
])
def test_real_llm_understands_requests(service, text, category):
    result = service.engine.match(text, 35.846, 10.606)
    assert result.intent.source == "llm"
    assert result.intent.category == category


def test_real_llm_says_no_for_veterinarian(service):
    result = service.engine.match("Je cherche un vétérinaire pour mon chat", 35.846, 10.606)
    assert result.intent.source == "llm"
    assert result.status == "aucun_prestataire"


def test_real_llm_explanations(service):
    result = service.recommend("fuite d'eau sous l'évier", 35.846, 10.606)
    assert result["mesures_llm"]["explications"] is not None
    assert all(r["explication"] for r in result["recommandations"])
