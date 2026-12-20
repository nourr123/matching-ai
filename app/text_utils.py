"""Normalisation de texte et comparaison floue (RapidFuzz)."""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

# Mots outils français et darija qui ne portent pas le besoin du client.
STOPWORDS = frozenset(
    """
    a au aux avec ce ces cet cette chez dans de des du elle en et est il ils j je la le les leur lui
    ma mais me mes mon ne nos notre nous on ou par pas plus pour qu que qui sa se ses son sur ta te
    tes ton tu un une vos votre vous y ai as avons ont suis es sommes etes sont fait faire veux voudrais
    besoin cherche recherche quelqu quelqu'un quelqu un urgent svp merci bonjour salut tres toute tout
    tous toutes maison chez moi mon ma mes
    nheb n7eb nhab nhib 3andi andi 3andna fi fil fel el l li w wel bech bach besh mta3i mte3i mta3
    mte3 ena enti inti howa hiya famma fama barcha behi ken kif 3la ala ya ye chkoun chnowa
    """.split()
)

_PUNCTUATION = re.compile(r"[^a-z0-9]+")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize(text: str) -> str:
    """Minuscules, sans accents ni ponctuation. Les chiffres sont gardés (arabizi : 3, 7, 9...)."""
    text = strip_accents(text.lower())
    return _PUNCTUATION.sub(" ", text).strip()


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    tokens = normalize(text).split()
    if keep_stopwords:
        return tokens
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def token_similarity(a: str, b: str) -> float:
    """Similarité entre deux mots déjà normalisés, entre 0 et 100.

    - Mots courts (< 5 lettres) : égalité stricte (sinon trop de faux positifs).
    - Préfixe commun (« robinet » / « robinetterie ») : 90.
    - Sinon : ratio de Levenshtein de RapidFuzz (gère les fautes de frappe).
    """
    if a == b:
        return 100.0
    if min(len(a), len(b)) < 5:
        return 0.0
    if a.startswith(b) or b.startswith(a):
        return 90.0
    return float(fuzz.ratio(a, b))


def best_similarity(word: str, candidates: list[str] | set[str]) -> float:
    return max((token_similarity(word, c) for c in candidates), default=0.0)
