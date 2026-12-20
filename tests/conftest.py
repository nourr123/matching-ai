"""Outils communs aux tests : faux client LLM (aucune clé API nécessaire) et fixtures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.data_loader import load_providers  # noqa: E402
from app.llm_client import LLMError  # noqa: E402
from app.models import LLMResponse, LLMUsage  # noqa: E402
from app.prompts import EXPLANATION_SYSTEM_PROMPT  # noqa: E402
from app.service import build_service  # noqa: E402

# Coordonnées des quartiers de requests.csv
KHEZAMA = (35.846, 10.606)
MSAKEN = (35.731, 10.581)
SAHLOUL = (35.836, 10.596)
MONASTIR = (35.764, 10.811)
KALAA_KEBIRA = (35.87, 10.535)
SOUSSE_RIADH = (35.803, 10.606)


def intent_json(categorie: str | None, mots_cles: list[str] | None = None, confiance: float = 0.9,
                secondaires: list[str] | None = None, reformulation: str = "") -> dict[str, Any]:
    """Réponse JSON type, identique à celle demandée au vrai LLM."""
    return {
        "probleme": reformulation,
        "reformulation": reformulation,
        "categorie": categorie,
        "categories_secondaires": secondaires or [],
        "mots_cles": mots_cles or [],
        "confiance": confiance,
        "dans_catalogue": categorie is not None,
    }


class FakeLLMClient:
    """Faux client : renvoie des réponses scriptées et enregistre les appels.

    - intents : {texte du client: JSON de compréhension}
    - explain : fonction (payload prestataires) -> JSON d'explications ; par défaut des phrases correctes
    - fail    : si True, chaque appel lève LLMError (simule une panne Groq)
    """

    model = "fake-model"

    def __init__(self, intents: dict[str, dict] | None = None,
                 explain: Callable[[list[dict]], dict] | None = None, fail: bool = False) -> None:
        self.intents = intents or {}
        self.explain = explain or default_explanations
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.0,
                      max_tokens: int = 1024) -> LLMResponse:
        self.calls.append((system_prompt, user_prompt))
        if self.fail:
            raise LLMError("panne simulée")
        usage = LLMUsage(model=self.model, latency_s=0.01, prompt_tokens=100, completion_tokens=20, total_tokens=120)
        if system_prompt == EXPLANATION_SYSTEM_PROMPT:
            payload = json.loads(user_prompt)["prestataires"]
            return LLMResponse(content=self.explain(payload), usage=usage)
        text = user_prompt.split('"""')[1]
        if text not in self.intents:
            raise AssertionError(f"Pas de réponse scriptée pour : {text!r}")
        return LLMResponse(content=self.intents[text], usage=usage)


def default_explanations(payload: list[dict]) -> dict:
    return {"explications": [
        {"id": p["id"], "phrase": f"{p['categorie']} à {p['quartier']}, à {p['distance']} de chez vous, noté {p['note']}."}
        for p in payload
    ]}


@pytest.fixture(scope="session")
def providers():
    return load_providers(ROOT / "data" / "providers.json")


@pytest.fixture
def settings(tmp_path):
    return Settings(groq_api_key=None, llm_cache_enabled=False, llm_cache_path=tmp_path / "cache.json")


@pytest.fixture
def make_service(providers, settings):
    def _make(llm=None, use_llm=True):
        return build_service(settings=settings, llm=llm, providers=providers, use_llm=use_llm and llm is not None)
    return _make
