"""Configuration centralisée, lue depuis les variables d'environnement (et le fichier .env).

Toutes les valeurs réglables du moteur (modèle Groq, pondérations du score, seuils)
sont ici, pour pouvoir les modifier sans toucher au code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Charge le fichier .env s'il existe (il est ignoré par Git : la clé n'est jamais versionnée).
load_dotenv(PROJECT_ROOT / ".env")


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"La variable {name} doit être un nombre (reçu : {raw!r}).") from exc


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, default))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "oui", "on"}


@dataclass(frozen=True)
class ScoringWeights:
    """Pondérations du score final. Elles sont renormalisées pour que leur somme vaille 1."""

    semantic: float = 0.70
    distance: float = 0.20
    rating: float = 0.10

    def normalized(self) -> "ScoringWeights":
        total = self.semantic + self.distance + self.rating
        if total <= 0 or min(self.semantic, self.distance, self.rating) < 0:
            raise ValueError("Les pondérations doivent être positives et de somme non nulle.")
        return ScoringWeights(self.semantic / total, self.distance / total, self.rating / total)


@dataclass(frozen=True)
class Settings:
    """Paramètres de l'application."""

    # --- LLM (Groq) ---
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-20b"
    groq_timeout_s: float = 20.0
    groq_max_retries: int = 3
    groq_reasoning_effort: str = "low"  # utilisé seulement pour les modèles gpt-oss
    llm_cache_enabled: bool = True
    llm_cache_path: Path = PROJECT_ROOT / ".cache" / "llm_cache.json"

    # --- Données ---
    providers_path: Path = PROJECT_ROOT / "data" / "providers.json"

    # --- Score ---
    weights: ScoringWeights = field(default_factory=ScoringWeights)
    distance_half_km: float = 5.0  # à cette distance, le score de distance vaut 0,5
    top_k: int = 5

    # --- Seuils (cas « aucun prestataire ») ---
    min_confidence: float = 0.45  # confiance minimale de la classification
    min_relevance: float = 0.50  # pertinence sémantique minimale d'un prestataire

    @property
    def llm_enabled(self) -> bool:
        return bool(self.groq_api_key)


def load_settings() -> Settings:
    """Construit les paramètres à partir de l'environnement."""
    weights = ScoringWeights(
        semantic=_env_float("WEIGHT_SEMANTIC", 0.70),
        distance=_env_float("WEIGHT_DISTANCE", 0.20),
        rating=_env_float("WEIGHT_RATING", 0.10),
    ).normalized()
    cache_path = os.getenv("LLM_CACHE_PATH", "").strip()
    providers_path = os.getenv("PROVIDERS_PATH", "").strip()
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip() or None,
        groq_model=os.getenv("GROQ_MODEL", "").strip() or "openai/gpt-oss-20b",
        groq_timeout_s=_env_float("GROQ_TIMEOUT", 20.0),
        groq_max_retries=_env_int("GROQ_MAX_RETRIES", 3),
        groq_reasoning_effort=os.getenv("GROQ_REASONING_EFFORT", "low").strip(),
        llm_cache_enabled=_env_bool("LLM_CACHE_ENABLED", True),
        llm_cache_path=Path(cache_path) if cache_path else Settings.llm_cache_path,
        providers_path=Path(providers_path) if providers_path else Settings.providers_path,
        weights=weights,
        distance_half_km=_env_float("DISTANCE_HALF_KM", 5.0),
        top_k=_env_int("TOP_K", 5),
        min_confidence=_env_float("MIN_CONFIDENCE", 0.45),
        min_relevance=_env_float("MIN_RELEVANCE", 0.50),
    )
