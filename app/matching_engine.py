"""Moteur de matching : compréhension -> filtrage -> distance -> score -> classement."""

from __future__ import annotations

from app.config import Settings
from app.geolocation import haversine_km, validate_coordinates
from app.intent_classifier import IntentClassifier
from app.models import Intent, MatchResult, Provider, ScoredProvider
from app.scoring import compute_score, intent_terms

STATUS_OK = "ok"
STATUS_NO_MATCH = "aucun_prestataire"
STATUS_NONE_AVAILABLE = "aucun_disponible"


class MatchingEngine:
    def __init__(self, providers: list[Provider], classifier: IntentClassifier, settings: Settings) -> None:
        if not providers:
            raise ValueError("La liste des prestataires est vide.")
        self.providers = providers
        self.classifier = classifier
        self.settings = settings

    def match(self, text: str, lat: float, lng: float) -> MatchResult:
        """Renvoie au plus `top_k` prestataires DISPONIBLES et pertinents, triés par score."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Le texte de la demande est vide.")
        validate_coordinates(lat, lng)
        text = text.strip()

        intent = self.classifier.classify(text)
        warnings = [intent.warning] if intent.warning else []

        if intent.category is None or intent.confidence < self.settings.min_confidence:
            return MatchResult(
                query=text,
                status=STATUS_NO_MATCH,
                message="Aucun prestataire adapté à cette demande dans notre catalogue.",
                intent=intent,
                warnings=warnings,
            )

        relevant = self._score_relevant_providers(intent, text, lat, lng)
        available = [item for item in relevant if item.provider.disponible]
        unavailable = [item for item in relevant if not item.provider.disponible]

        if not available:
            return MatchResult(
                query=text,
                status=STATUS_NONE_AVAILABLE if unavailable else STATUS_NO_MATCH,
                message="Des prestataires correspondent mais aucun n'est disponible actuellement."
                if unavailable
                else "Aucun prestataire adapté à cette demande dans notre catalogue.",
                intent=intent,
                unavailable=unavailable,
                warnings=warnings,
            )
        return MatchResult(
            query=text,
            status=STATUS_OK,
            message=f"{min(len(available), self.settings.top_k)} prestataire(s) trouvé(s).",
            intent=intent,
            recommendations=available[: self.settings.top_k],
            unavailable=unavailable,
            warnings=warnings,
        )

    def _score_relevant_providers(self, intent: Intent, text: str, lat: float, lng: float) -> list[ScoredProvider]:
        """Calcule le score des prestataires pertinents uniquement (la distance ou la note
        ne peuvent jamais « repêcher » un prestataire hors sujet)."""
        terms = intent_terms(intent, text)
        scored: list[ScoredProvider] = []
        for provider in self.providers:
            distance_km = haversine_km(lat, lng, provider.lat, provider.lng)
            breakdown = compute_score(
                provider, intent, terms, distance_km, self.settings.weights, self.settings.distance_half_km
            )
            if breakdown.category > 0 and breakdown.semantic >= self.settings.min_relevance:
                scored.append(ScoredProvider(provider=provider, distance_km=distance_km, breakdown=breakdown))
        # Tri : score décroissant, puis distance croissante en cas d'égalité.
        scored.sort(key=lambda item: (-item.score, item.distance_km))
        return scored
