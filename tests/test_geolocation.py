from __future__ import annotations

import pytest

from app.geolocation import distance_score, haversine_km, validate_coordinates


def test_same_point_is_zero_km():
    assert haversine_km(35.8256, 10.6084, 35.8256, 10.6084) == pytest.approx(0.0, abs=1e-9)


def test_paris_london_reference_distance():
    # Distance de référence connue : ~343,5 km entre Paris et Londres.
    assert haversine_km(48.8566, 2.3522, 51.5074, -0.1278) == pytest.approx(343.5, abs=1.0)


def test_one_degree_of_latitude_is_about_111_km():
    assert haversine_km(35.0, 10.0, 36.0, 10.0) == pytest.approx(111.2, abs=0.2)


def test_distance_is_symmetric():
    a = haversine_km(35.846, 10.606, 35.764, 10.811)
    b = haversine_km(35.764, 10.811, 35.846, 10.606)
    assert a == pytest.approx(b)


def test_khezama_to_p02_is_short():
    assert haversine_km(35.846, 10.606, 35.84855, 10.60579) == pytest.approx(0.28, abs=0.02)


def test_distance_score_shape():
    assert distance_score(0) == 1.0
    assert distance_score(5, half_km=5) == pytest.approx(0.5)
    assert distance_score(1) > distance_score(10) > distance_score(50) > 0


def test_distance_score_rejects_negative():
    with pytest.raises(ValueError):
        distance_score(-1)


@pytest.mark.parametrize("lat, lng", [(91, 0), (0, 181), (float("nan"), 0)])
def test_invalid_coordinates(lat, lng):
    with pytest.raises(ValueError):
        validate_coordinates(lat, lng)
