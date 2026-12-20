"""Évaluation top-1 : python evaluate.py requests.csv

Pour chaque ligne du CSV : appel du moteur avec (texte, lat, lng) UNIQUEMENT, puis comparaison
du 1er prestataire proposé avec la colonne attendu_top1 (qui ne sert qu'ici, jamais au matching).
Si attendu_top1 est vide ou vaut AUCUN / NONE / -, la bonne réponse est « aucun prestataire ».
Les explications LLM (partie B) ne sont pas générées ici, pour éviter des appels inutiles.
"""

from __future__ import annotations

import argparse
import sys
import time

from app.data_loader import DataError, load_requests_csv
from app.service import build_service

NO_MATCH_LABELS = {"", "aucun", "none", "-", "null"}
NO_MATCH_DISPLAY = "AUCUN"
DEFAULT_LLM_PAUSE_S = 3.0  # le palier gratuit de Groq limite le nombre de requêtes et de tokens par minute


def expected_label(raw: str) -> str:
    return NO_MATCH_DISPLAY if raw.strip().lower() in NO_MATCH_LABELS else raw.strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Top-1 accuracy du moteur de matching sur un fichier CSV.")
    parser.add_argument("csv_path", help="CSV au format de requests.csv (id, langue, texte, quartier_client, lat, lng, attendu_top1).")
    parser.add_argument("--offline", action="store_true", help="Forcer le mode secours (sans LLM).")
    parser.add_argument("--sleep", type=float, default=None,
                        help="Pause (s) entre deux demandes. Par défaut : 3 s en mode LLM (limites Groq), 0 hors ligne.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    try:
        rows = load_requests_csv(args.csv_path)
    except DataError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2
    if not rows:
        print("Aucune demande dans le fichier.", file=sys.stderr)
        return 2

    service = build_service(use_llm=not args.offline)
    llm_active = service.explainer.llm is not None
    pause = args.sleep if args.sleep is not None else (DEFAULT_LLM_PAUSE_S if llm_active else 0.0)
    correct, modes, durations = 0, set(), []
    print(f"{'ID':<6}| {'Attendu':<8}| {'Prédit':<8}| {'Score':>6} | {'Mode':<8}| Résultat")
    print("-" * 58)
    for index, row in enumerate(rows):
        if index and pause:
            time.sleep(pause)
        started = time.perf_counter()
        result = service.engine.match(row.texte, row.lat, row.lng)
        durations.append(time.perf_counter() - started)
        expected = expected_label(row.attendu_top1)
        predicted = result.top1_id or NO_MATCH_DISPLAY
        score = f"{result.recommendations[0].score:.1f}" if result.recommendations else "-"
        ok = predicted == expected
        correct += ok
        modes.add(result.intent.source)
        print(f"{row.id:<6}| {expected:<8}| {predicted:<8}| {score:>6} | {result.intent.source:<8}| "
              f"{'Correct' if ok else 'Incorrect'}")
        for warning in result.warnings:
            print(f"      [!] {warning}")

    total = len(rows)
    print("-" * 58)
    print(f"Accuracy : {correct} / {total} = {100 * correct / total:.0f} %")
    print(f"Mode(s) de compréhension utilisé(s) : {', '.join(sorted(modes))}")
    print(f"Temps moyen par demande : {sum(durations) / total:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
