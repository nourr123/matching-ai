"""Formule de score : pertinence sémantique + proximité + note.

score final (0 à 100) = 100 × (w_sens × pertinence + w_distance × proximité + w_note × note/5)

pertinence = 0,9 × correspondance_catégorie + 0,1 × correspondance_description
    correspondance_catégorie : 1 si catégorie principale comprise, 0,7 si catégorie secondaire, 0 sinon
    correspondance_description : 1 si au moins un mot de la description du prestataire (ex. « placards »,
                                 « panne de courant ») se retrouve dans la demande comprise, sinon 0
proximité  = 1 / (1 + distance_km / demi_distance)   (vaut 0,5 à `demi_distance` km)
"""

from __future__ import annotations

from app.config import ScoringWeights
from app.geolocation import distance_score
from app.models import Intent, Provider, ScoreBreakdown
from app.text_utils import best_similarity, tokenize

CATEGORY_MAIN = 1.0
CATEGORY_SECONDARY = 0.7
CATEGORY_SHARE = 0.9  # part de la catégorie dans la pertinence sémantique
DESCRIPTION_SHARE = 0.1  # part de la description dans la pertinence sémantique
DESCRIPTION_SATURATION = 1  # 1 mot de spécialité retrouvé suffit (évite de sur-récompenser les mots génériques)
FUZZY_THRESHOLD = 85.0


def category_match(provider: Provider, intent: Intent) -> float:
    if intent.category and provider.categorie == intent.category:
        return CATEGORY_MAIN
    if provider.categorie in intent.secondary_categories:
        return CATEGORY_SECONDARY
    return 0.0


def intent_terms(intent: Intent, original_text: str) -> set[str]:
    """Mots représentant la demande : mots-clés du LLM + reformulation + texte du client."""
    parts = [*intent.keywords, intent.reformulation, intent.problem, original_text]
    return set(tokenize(" ".join(parts)))


def description_match(provider: Provider, terms: set[str]) -> float:
    """La description du prestataire mentionne-t-elle explicitement ce que le client demande ? (0 à 1)"""
    if not terms:
        return 0.0
    description_words = set(tokenize(provider.description))
    matched = sum(1 for word in description_words if best_similarity(word, terms) >= FUZZY_THRESHOLD)
    return min(1.0, matched / DESCRIPTION_SATURATION)


def semantic_relevance(category_score: float, description_score: float) -> float:
    return CATEGORY_SHARE * category_score + DESCRIPTION_SHARE * description_score


def rating_score(note: float) -> float:
    return max(0.0, min(1.0, note / 5.0))


def compute_score(
    provider: Provider,
    intent: Intent,
    terms: set[str],
    distance_km: float,
    weights: ScoringWeights,
    distance_half_km: float,
) -> ScoreBreakdown:
    category_score = category_match(provider, intent)
    description_score = description_match(provider, terms)
    semantic = semantic_relevance(category_score, description_score)
    proximity = distance_score(distance_km, distance_half_km)
    rating = rating_score(provider.note)
    final = 100.0 * (weights.semantic * semantic + weights.distance * proximity + weights.rating * rating)
    return ScoreBreakdown(
        category=round(category_score, 3),
        description=round(description_score, 3),
        semantic=round(semantic, 3),
        distance=round(proximity, 3),
        rating=round(rating, 3),
        final=round(final, 2),
    )
