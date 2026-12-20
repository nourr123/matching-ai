from __future__ import annotations

import pytest

import evaluate
from app.data_loader import DataError, load_requests_csv

HEADER = "id,langue,texte,quartier_client,lat,lng,attendu_top1\n"


def test_evaluate_reports_accuracy_and_handles_no_match_rows(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    csv_path = tmp_path / "demo.csv"
    csv_path.write_text(
        HEADER
        + 'X1,fr,"Mon climatiseur ne refroidit plus",Sahloul,35.836,10.596,P08\n'
        + 'X2,fr,"Je cherche un vétérinaire pour mon chat",Khezama,35.846,10.606,AUCUN\n',
        encoding="utf-8",
    )
    assert evaluate.main([str(csv_path), "--offline"]) == 0
    out = capsys.readouterr().out
    assert "Accuracy : 2 / 2 = 100 %" in out


def test_missing_columns_are_reported(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("id,texte\nR1,bonjour\n", encoding="utf-8")
    with pytest.raises(DataError):
        load_requests_csv(bad)


def test_expected_label_normalisation():
    assert evaluate.expected_label("") == "AUCUN"
    assert evaluate.expected_label("none") == "AUCUN"
    assert evaluate.expected_label(" P02 ") == "P02"
