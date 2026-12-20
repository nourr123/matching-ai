"""Assemblage des modules et points d'entrée publics : match() et recommend()."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from app.config import Settings, load_settings
from app.data_loader import load_providers
from app.explanation_generator import ExplanationGenerator
from app.intent_classifier import FallbackIntentClassifier, HybridIntentClassifier, LLMIntentClassifier
from app.llm_client import GroqLLMClient, JsonFileCache, LLMClient
from app.matching_engine import MatchingEngine
from app.models import Provider


@dataclass
class MatchingService:
    engine: MatchingEngine
    explainer: ExplanationGenerator

    def match(self, text: str, lat: float, lng: float) -> dict[str, Any]:
        """Partie A : top 5 avec score et distance, sans explication (aucun 2e appel LLM)."""
        return self.engine.match(text, lat, lng).to_dict()

    def recommend(self, text: str, lat: float, lng: float) -> dict[str, Any]:
        """Parties A + B : top 5 + une phrase d'explication générée par le LLM pour chacun."""
        result = self.engine.match(text, lat, lng)
        output = result.to_dict()
        batch = self.explainer.generate(result.intent, result.recommendations)
        for entry in output["recommandations"]:
            explanation = batch.explanations[entry["id"]]
            entry["explication"] = explanation.text
            entry["source_explication"] = explanation.source
        if batch.error:
            output["avertissements"].append(batch.error)
        output["mesures_llm"] = {
            "comprehension": result.intent.usage.to_dict() if result.intent.usage else None,
            "explications": batch.usage.to_dict() if batch.usage else None,
        }
        return output


def build_llm_client(settings: Settings) -> LLMClient | None:
    if not settings.llm_enabled:
        return None
    cache = JsonFileCache(settings.llm_cache_path) if settings.llm_cache_enabled else None
    return GroqLLMClient(
        api_key=settings.groq_api_key or "",
        model=settings.groq_model,
        timeout_s=settings.groq_timeout_s,
        max_retries=settings.groq_max_retries,
        reasoning_effort=settings.groq_reasoning_effort,
        cache=cache,
    )


def build_service(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    providers: list[Provider] | None = None,
    use_llm: bool = True,
) -> MatchingService:
    """Construit le service. `llm` permet d'injecter un faux client (tests)."""
    settings = settings or load_settings()
    providers = providers if providers is not None else load_providers(settings.providers_path)
    if not use_llm:
        llm = None
    elif llm is None:
        llm = build_llm_client(settings)
    llm_classifier = LLMIntentClassifier(llm, providers) if llm is not None else None
    classifier = HybridIntentClassifier(llm_classifier, FallbackIntentClassifier(providers))
    engine = MatchingEngine(providers, classifier, settings)
    return MatchingService(engine=engine, explainer=ExplanationGenerator(llm, providers))


@lru_cache(maxsize=1)
def default_service() -> MatchingService:
    return build_service()


def match(text: str, lat: float, lng: float) -> dict[str, Any]:
    """Fonction demandée par l'énoncé (A1) : les 5 meilleurs prestataires avec score et distance."""
    return default_service().match(text, lat, lng)


def recommend(text: str, lat: float, lng: float) -> dict[str, Any]:
    """match() + explications en français générées par le LLM (partie B)."""
    return default_service().recommend(text, lat, lng)
