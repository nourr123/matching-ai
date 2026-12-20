"""Structures de données partagées par tous les modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Provider:
    """Un prestataire, tel que décrit dans providers.json."""

    id: str
    categorie: str
    description: str
    quartier: str
    lat: float
    lng: float
    note: float
    disponible: bool


@dataclass(frozen=True)
class LLMUsage:
    """Mesures d'un appel LLM, lues dans la réponse de l'API (jamais estimées)."""

    model: str
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LLMResponse:
    """Réponse JSON d'un appel LLM + mesures associées."""

    content: dict[str, Any]
    usage: LLMUsage


@dataclass(frozen=True)
class Intent:
    """Ce que le système a compris de la demande du client."""

    category: str | None  # catégorie principale (exactement l'une du catalogue) ou None
    secondary_categories: tuple[str, ...] = ()
    problem: str = ""
    reformulation: str = ""
    keywords: tuple[str, ...] = ()
    confidence: float = 0.0
    in_catalog: bool = False
    source: str = "llm"  # "llm" ou "secours" (mode dégradé sans LLM)
    warning: str | None = None  # renseigné quand le mode secours a été utilisé
    usage: LLMUsage | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["secondary_categories"] = list(self.secondary_categories)
        data["keywords"] = list(self.keywords)
        return data


@dataclass(frozen=True)
class ScoreBreakdown:
    """Détail du score d'un prestataire (chaque composante est entre 0 et 1)."""

    category: float
    description: float
    semantic: float
    distance: float
    rating: float
    final: float  # entre 0 et 100


@dataclass(frozen=True)
class ScoredProvider:
    provider: Provider
    distance_km: float
    breakdown: ScoreBreakdown

    @property
    def score(self) -> float:
        return self.breakdown.final

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.provider.id,
            "categorie": self.provider.categorie,
            "description": self.provider.description,
            "quartier": self.provider.quartier,
            "disponible": self.provider.disponible,
            "note": self.provider.note,
            "distance_km": round(self.distance_km, 2),
            "score": round(self.score, 1),
            "detail_score": asdict(self.breakdown),
        }


@dataclass
class MatchResult:
    """Résultat complet d'un appel à match()."""

    query: str
    status: str  # "ok" ou "aucun_prestataire"
    message: str
    intent: Intent
    recommendations: list[ScoredProvider] = field(default_factory=list)
    unavailable: list[ScoredProvider] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def top1_id(self) -> str | None:
        return self.recommendations[0].provider.id if self.recommendations else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "requete": self.query,
            "statut": self.status,
            "message": self.message,
            "mode": self.intent.source,
            "comprehension": self.intent.to_dict(),
            "recommandations": [item.to_dict() for item in self.recommendations],
            "indisponibles_pertinents": [item.to_dict() for item in self.unavailable],
            "avertissements": list(self.warnings),
        }
