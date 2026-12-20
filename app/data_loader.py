"""Chargement et validation des données (providers.json, fichiers CSV de demandes)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from app.models import Provider

REQUIRED_PROVIDER_FIELDS = ("id", "categorie", "description", "quartier", "lat", "lng", "note", "disponible")
REQUIRED_CSV_COLUMNS = ("id", "texte", "lat", "lng", "attendu_top1")


class DataError(ValueError):
    """Données d'entrée invalides."""


def _parse_provider(raw: dict, index: int) -> Provider:
    missing = [name for name in REQUIRED_PROVIDER_FIELDS if name not in raw]
    if missing:
        raise DataError(f"Prestataire n°{index} : champs manquants {missing}.")
    try:
        provider = Provider(
            id=str(raw["id"]).strip(),
            categorie=str(raw["categorie"]).strip(),
            description=str(raw["description"]).strip(),
            quartier=str(raw["quartier"]).strip(),
            lat=float(raw["lat"]),
            lng=float(raw["lng"]),
            note=float(raw["note"]),
            disponible=bool(raw["disponible"]),
        )
    except (TypeError, ValueError) as exc:
        raise DataError(f"Prestataire n°{index} : valeur invalide ({exc}).") from exc
    if not -90 <= provider.lat <= 90 or not -180 <= provider.lng <= 180:
        raise DataError(f"Prestataire {provider.id} : coordonnées hors limites.")
    if not 0 <= provider.note <= 5:
        raise DataError(f"Prestataire {provider.id} : la note doit être entre 0 et 5.")
    return provider


def load_providers(path: str | Path) -> list[Provider]:
    """Charge la liste des prestataires depuis un fichier JSON et vérifie chaque entrée."""
    path = Path(path)
    try:
        raw_list = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DataError(f"Fichier introuvable : {path}") from exc
    except json.JSONDecodeError as exc:
        raise DataError(f"JSON invalide dans {path} : {exc}") from exc
    if not isinstance(raw_list, list) or not raw_list:
        raise DataError(f"{path} doit contenir une liste non vide de prestataires.")
    providers = [_parse_provider(raw, index) for index, raw in enumerate(raw_list, start=1)]
    ids = [p.id for p in providers]
    if len(ids) != len(set(ids)):
        raise DataError("Identifiants de prestataires en double.")
    return providers


def list_categories(providers: list[Provider]) -> list[str]:
    """Catégories réellement présentes dans les données, dans l'ordre d'apparition."""
    return list(dict.fromkeys(p.categorie for p in providers))


@dataclass(frozen=True)
class EvaluationRow:
    id: str
    texte: str
    lat: float
    lng: float
    attendu_top1: str


def load_requests_csv(path: str | Path) -> list[EvaluationRow]:
    """Charge un CSV au format de requests.csv (colonnes : id, texte, lat, lng, attendu_top1...)."""
    path = Path(path)
    if not path.exists():
        raise DataError(f"Fichier introuvable : {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = [c.strip() for c in (reader.fieldnames or [])]
        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in columns]
        if missing:
            raise DataError(f"Colonnes manquantes dans {path} : {missing}")
        rows: list[EvaluationRow] = []
        for line_number, raw in enumerate(reader, start=2):
            raw = {(k or "").strip(): (v or "").strip() for k, v in raw.items()}
            if not raw.get("texte"):
                continue  # ligne vide
            try:
                rows.append(
                    EvaluationRow(
                        id=raw["id"],
                        texte=raw["texte"],
                        lat=float(raw["lat"]),
                        lng=float(raw["lng"]),
                        attendu_top1=raw["attendu_top1"],
                    )
                )
            except ValueError as exc:
                raise DataError(f"Ligne {line_number} de {path} : lat/lng invalides.") from exc
    return rows
