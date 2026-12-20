"""Calcul de distance (Haversine) et score de proximité."""

from __future__ import annotations

import math

EARTH_RADIUS_KM = 6371.0


def validate_coordinates(lat: float, lng: float) -> None:
    """Lève ValueError si les coordonnées ne sont pas valides."""
    if not isinstance(lat, (int, float)) or not isinstance(lng, (int, float)):
        raise ValueError("lat et lng doivent être des nombres.")
    if math.isnan(lat) or math.isnan(lng) or not -90 <= lat <= 90 or not -180 <= lng <= 180:
        raise ValueError(f"Coordonnées invalides : lat={lat}, lng={lng}.")


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Distance « à vol d'oiseau » en km entre deux points GPS (formule de Haversine)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lng2 - lng1)
    a = math.sin(delta_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def distance_score(distance_km: float, half_km: float = 5.0) -> float:
    """Transforme une distance en score entre 0 et 1.

    score = 1 / (1 + d / half_km) : 1 à 0 km, 0,5 à `half_km` km, puis décroît doucement.
    """
    if distance_km < 0:
        raise ValueError("La distance ne peut pas être négative.")
    if half_km <= 0:
        raise ValueError("half_km doit être strictement positif.")
    return 1.0 / (1.0 + distance_km / half_km)
