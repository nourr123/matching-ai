"""Partie B : une phrase d'explication en français par prestataire, générée par le LLM.

Protection contre les inventions :
1. le LLM ne reçoit QUE les données réelles (distance et note calculées par notre code) ;
2. le prompt interdit toute information absente et impose de recopier distance et note ;
3. chaque phrase est vérifiée : bon identifiant, pas de nombre inconnu, pas d'autre quartier ;
4. une phrase rejetée (ou un échec de Groq) est remplacée par un texte construit à partir des
   données, et signalé comme tel (source = "secours").
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from app.llm_client import LLMClient, LLMError
from app.models import Intent, LLMUsage, Provider, ScoredProvider
from app.prompts import EXPLANATION_SYSTEM_PROMPT, build_explanation_user_prompt
from app.text_utils import normalize

logger = logging.getLogger(__name__)

MAX_SENTENCE_CHARS = 300
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass(frozen=True)
class Explanation:
    provider_id: str
    text: str
    source: str  # "llm" ou "secours"
    rejection_reason: str | None = None


@dataclass(frozen=True)
class ExplanationBatch:
    explanations: dict[str, Explanation]
    usage: LLMUsage | None
    error: str | None = None


def format_distance(distance_km: float) -> str:
    """1.234 -> « 1,2 km » ; 0.28 -> « 280 m » (format français)."""
    if distance_km < 1:
        return f"{max(10, round(distance_km * 1000, -1)):.0f} m"
    return f"{distance_km:.1f} km".replace(".", ",")


def format_rating(note: float) -> str:
    return f"{note:.1f}/5".replace(".", ",")


def provider_payload(item: ScoredProvider) -> dict[str, Any]:
    """Seules données transmises au LLM pour un prestataire (rien d'autre)."""
    p = item.provider
    return {
        "id": p.id,
        "categorie": p.categorie,
        "description": p.description,
        "quartier": p.quartier,
        "distance": format_distance(item.distance_km),
        "note": format_rating(p.note),
        "disponible": "oui" if p.disponible else "non",
    }


def fallback_sentence(item: ScoredProvider) -> str:
    """Phrase construite uniquement à partir des données (utilisée si le LLM échoue)."""
    p = item.provider
    return (
        f"{p.categorie} : {p.description.rstrip('.')}. Basé à {p.quartier}, "
        f"à {format_distance(item.distance_km)} de chez vous, noté {format_rating(p.note)}."
    )


def _canonical_number(raw: str) -> str:
    return raw.replace(",", ".").rstrip("0").rstrip(".") if "." in raw.replace(",", ".") else raw


def _allowed_numbers(item: ScoredProvider) -> set[str]:
    texts = [format_distance(item.distance_km), format_rating(item.provider.note), item.provider.description]
    return {_canonical_number(n) for text in texts for n in _NUMBER.findall(text)}


def validate_sentence(sentence: str, item: ScoredProvider, all_quarters: set[str]) -> str | None:
    """Renvoie None si la phrase est acceptable, sinon la raison du rejet."""
    if not sentence or len(sentence) > MAX_SENTENCE_CHARS:
        return "phrase vide ou trop longue"
    unknown = {_canonical_number(n) for n in _NUMBER.findall(sentence)} - _allowed_numbers(item)
    if unknown:
        return f"nombre(s) absent(s) des données : {sorted(unknown)}"
    normalized_sentence = f" {normalize(sentence)} "
    own_quarter = normalize(item.provider.quartier)
    for quarter in all_quarters - {own_quarter}:
        if f" {quarter} " in normalized_sentence and quarter not in own_quarter:
            return f"quartier incorrect mentionné : {quarter}"
    return None


class ExplanationGenerator:
    """Génère les explications de tous les prestataires recommandés en UN SEUL appel LLM."""

    def __init__(self, llm: LLMClient | None, providers: list[Provider]) -> None:
        self.llm = llm
        self.all_quarters = {normalize(p.quartier) for p in providers}

    def generate(self, intent: Intent, items: list[ScoredProvider]) -> ExplanationBatch:
        if not items:
            return ExplanationBatch(explanations={}, usage=None)
        if self.llm is None:
            return self._all_fallback(items, "Aucune clé GROQ_API_KEY : explications non générées par le LLM.")

        need = intent.reformulation or intent.problem or ""
        user_prompt = build_explanation_user_prompt(need, [provider_payload(i) for i in items])
        try:
            response = self.llm.complete_json(EXPLANATION_SYSTEM_PROMPT, user_prompt, temperature=0.2, max_tokens=1500)
        except LLMError as exc:
            logger.warning("Explications LLM indisponibles : %s", exc)
            return self._all_fallback(items, f"Génération LLM échouée ({exc}).")

        sentences = self._extract_sentences(response.content)
        explanations: dict[str, Explanation] = {}
        for item in items:
            pid = item.provider.id
            sentence = sentences.get(pid, "")
            reason = validate_sentence(sentence, item, self.all_quarters) if sentence else "identifiant absent de la réponse"
            if reason is None:
                explanations[pid] = Explanation(pid, sentence, "llm")
            else:
                logger.warning("Explication rejetée pour %s : %s", pid, reason)
                explanations[pid] = Explanation(pid, fallback_sentence(item), "secours", reason)
        return ExplanationBatch(explanations=explanations, usage=response.usage)

    @staticmethod
    def _extract_sentences(content: dict[str, Any]) -> dict[str, str]:
        """{id: phrase}. Les identifiants qui ne font pas partie de la demande sont ignorés plus loin."""
        result: dict[str, str] = {}
        entries = content.get("explications", [])
        if not isinstance(entries, list):
            return result
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str) and isinstance(entry.get("phrase"), str):
                result.setdefault(entry["id"].strip(), " ".join(entry["phrase"].split()))
        return result

    @staticmethod
    def _all_fallback(items: list[ScoredProvider], error: str) -> ExplanationBatch:
        explanations = {
            i.provider.id: Explanation(i.provider.id, fallback_sentence(i), "secours", error) for i in items
        }
        return ExplanationBatch(explanations=explanations, usage=None, error=error)
