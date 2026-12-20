"""Compréhension de la demande : quelle catégorie de service le client cherche-t-il ?

Trois classes :
- LLMIntentClassifier      : le LLM (Groq) lit la demande et renvoie un JSON structuré.
- FallbackIntentClassifier : mode secours sans LLM (normalisation + lexique + RapidFuzz).
- HybridIntentClassifier   : essaie le LLM, bascule sur le secours en cas d'échec.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import replace
from typing import Any, Protocol

from app.data_loader import list_categories
from app.llm_client import LLMClient, LLMError
from app.models import Intent, Provider
from app.prompts import build_intent_system_prompt, build_intent_user_prompt
from app.synonyms import FALLBACK_LEXICON, OUT_OF_CATALOG_HINTS
from app.text_utils import best_similarity, normalize, tokenize

logger = logging.getLogger(__name__)

SOURCE_LLM = "llm"
SOURCE_FALLBACK = "secours"


class IntentClassifier(Protocol):
    def classify(self, text: str) -> Intent: ...


def descriptions_by_category(providers: list[Provider]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for provider in providers:
        grouped.setdefault(provider.categorie, [])
        if provider.description not in grouped[provider.categorie]:
            grouped[provider.categorie].append(provider.description)
    return grouped


class CategoryResolver:
    """Ramène un nom de catégorie proposé par le LLM à une catégorie EXISTANTE (ou None).

    Le LLM ne peut donc jamais introduire une catégorie inventée.
    """

    def __init__(self, categories: list[str]) -> None:
        self._by_normalized = {normalize(c): c for c in categories}

    def resolve(self, value: Any) -> str | None:
        if not isinstance(value, str) or not value.strip():
            return None
        return self._by_normalized.get(normalize(value))


def _clamp(value: Any, low: float = 0.0, high: float = 1.0) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _string_list(value: Any, limit: int = 8) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(str(item).strip() for item in value if str(item).strip())[:limit]


class LLMIntentClassifier:
    """Classification par le LLM, avec validation stricte de sa réponse."""

    def __init__(self, llm: LLMClient, providers: list[Provider]) -> None:
        self.llm = llm
        self.resolver = CategoryResolver(list_categories(providers))
        self.system_prompt = build_intent_system_prompt(descriptions_by_category(providers))

    def classify(self, text: str) -> Intent:
        response = self.llm.complete_json(
            self.system_prompt, build_intent_user_prompt(text), temperature=0.0, max_tokens=1024
        )
        data = response.content
        category = self.resolver.resolve(data.get("categorie"))
        secondary = tuple(
            dict.fromkeys(
                c for c in (self.resolver.resolve(v) for v in _string_list(data.get("categories_secondaires"), 4))
                if c and c != category
            )
        )[:2]
        in_catalog = bool(data.get("dans_catalogue", category is not None)) and category is not None
        if data.get("categorie") and category is None:
            logger.warning("Catégorie inconnue proposée par le LLM, ignorée : %r", data.get("categorie"))
        return Intent(
            category=category if in_catalog else None,
            secondary_categories=secondary if in_catalog else (),
            problem=str(data.get("probleme", "")).strip(),
            reformulation=str(data.get("reformulation", "")).strip(),
            keywords=_string_list(data.get("mots_cles")),
            confidence=_clamp(data.get("confiance")) if in_catalog else 0.0,
            in_catalog=in_catalog,
            source=SOURCE_LLM,
            usage=response.usage,
        )


class FallbackIntentClassifier:
    """Mode secours (moins performant que le LLM) : lexique français/darija + RapidFuzz.

    Pour chaque catégorie on additionne des « indices » trouvés dans la demande :
    - mot du lexique (avec tolérance aux fautes) : 1 point ; expression de plusieurs mots : 2 points ;
    - mot propre à la catégorie dans le nom ou la description des prestataires : 0,5 point.
    Confiance = meilleur / (meilleur + deuxième + 1) : élevée si les indices sont nombreux ET sans ambiguïté.
    """

    FUZZY_THRESHOLD = 85.0

    def __init__(self, providers: list[Provider]) -> None:
        self.categories = list_categories(providers)
        self.vocabulary = self._build_vocabulary(providers)

    def _build_vocabulary(self, providers: list[Provider]) -> dict[str, dict[str, float]]:
        lexicon_by_norm = {normalize(k): v for k, v in FALLBACK_LEXICON.items()}
        # Mots tirés des données : on ne garde que ceux propres à UNE catégorie (discriminants).
        data_words: dict[str, set[str]] = {c: set() for c in self.categories}
        for provider in providers:
            data_words[provider.categorie].update(tokenize(f"{provider.categorie} {provider.description}"))
        word_frequency = Counter(word for words in data_words.values() for word in words)

        vocabulary: dict[str, dict[str, float]] = {}
        for category in self.categories:
            terms = {word: 0.5 for word in data_words[category] if word_frequency[word] == 1 and len(word) > 2}
            for term in lexicon_by_norm.get(normalize(category), []):
                term = normalize(term)
                terms[term] = 2.0 if " " in term else 1.0
            vocabulary[category] = terms
        return vocabulary

    def _category_score(self, normalized_text: str, tokens: list[str], terms: dict[str, float]) -> tuple[float, list[str]]:
        padded = f" {normalized_text} "
        score, found = 0.0, []
        for term, weight in terms.items():
            if " " in term:
                hit = f" {term} " in padded
            else:
                hit = best_similarity(term, tokens) >= self.FUZZY_THRESHOLD
            if hit:
                score += weight
                found.append(term)
        return score, found

    def classify(self, text: str) -> Intent:
        normalized_text = normalize(text)
        tokens = tokenize(text)
        scored = []
        for category in self.categories:
            score, found = self._category_score(normalized_text, tokens, self.vocabulary[category])
            scored.append((score, category, found))
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_category, found = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        confidence = best_score / (best_score + second_score + 1.0)

        out_of_catalog = any(t in OUT_OF_CATALOG_HINTS for t in tokens)
        if best_score <= 0 or (out_of_catalog and best_score < 2.0):
            return Intent(category=None, reformulation=text, keywords=tuple(tokens[:6]),
                          confidence=0.0, in_catalog=False, source=SOURCE_FALLBACK)
        secondary = tuple(c for s, c, _ in scored[1:3] if s >= max(1.0, 0.75 * best_score))
        return Intent(
            category=best_category,
            secondary_categories=secondary,
            problem="",
            reformulation=text,
            keywords=tuple(found[:6]),
            confidence=round(confidence, 3),
            in_catalog=True,
            source=SOURCE_FALLBACK,
        )


class HybridIntentClassifier:
    """LLM d'abord ; en cas d'absence de clé ou d'erreur Groq, mode secours (signalé)."""

    def __init__(self, llm_classifier: LLMIntentClassifier | None, fallback: FallbackIntentClassifier) -> None:
        self.llm_classifier = llm_classifier
        self.fallback = fallback

    def classify(self, text: str) -> Intent:
        if self.llm_classifier is None:
            warning = "Aucune clé GROQ_API_KEY : mode secours (lexique + RapidFuzz), moins performant que le LLM."
            return replace(self.fallback.classify(text), warning=warning)
        try:
            return self.llm_classifier.classify(text)
        except LLMError as exc:
            logger.warning("LLM indisponible, bascule en mode secours : %s", exc)
            warning = f"LLM indisponible ({exc}) : mode secours utilisé, moins performant que le LLM."
            return replace(self.fallback.classify(text), warning=warning)
