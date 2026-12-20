"""Démo en ligne de commande.

Exemples :
    python main.py "il y a de l'eau partout dans ma cuisine" --lat 35.846 --lng 10.606
    python main.py "nheb trisien bech ybadel prise" --no-explain
    python main.py "je cherche un vétérinaire pour mon chat" --json
"""

from __future__ import annotations

import argparse
import json
import sys

from app.service import build_service

# Centre de Sousse, utilisé si le client ne donne pas sa position.
DEFAULT_LAT, DEFAULT_LNG = 35.8256, 10.6084


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Matchy+ : trouver les meilleurs prestataires pour une demande.")
    parser.add_argument("texte", help="Demande du client (français, darija ou mélange).")
    parser.add_argument("--lat", type=float, default=DEFAULT_LAT, help="Latitude du client.")
    parser.add_argument("--lng", type=float, default=DEFAULT_LNG, help="Longitude du client.")
    parser.add_argument("--no-explain", action="store_true", help="Ne pas générer les explications LLM.")
    parser.add_argument("--offline", action="store_true", help="Forcer le mode secours (sans LLM).")
    parser.add_argument("--json", action="store_true", help="Afficher le résultat brut en JSON.")
    return parser.parse_args(argv)


def print_human(result: dict) -> None:
    comp = result["comprehension"]
    print(f"\nDemande   : {result['requete']}")
    print(f"Mode      : {result['mode']}")
    print(f"Compris   : {comp['reformulation'] or '-'}")
    print(f"Catégorie : {comp['category'] or 'aucune'} (confiance {comp['confidence']:.2f})")
    for warning in result["avertissements"]:
        print(f"[!] {warning}")
    print(f"Statut    : {result['statut']} - {result['message']}\n")
    for rank, rec in enumerate(result["recommandations"], start=1):
        print(f"{rank}. {rec['id']} | {rec['categorie']} | {rec['quartier']} | "
              f"{rec['distance_km']:.2f} km | note {rec['note']} | score {rec['score']:.1f}/100")
        if "explication" in rec:
            print(f"   -> {rec['explication']}  [{rec['source_explication']}]")
    if result["indisponibles_pertinents"]:
        ids = ", ".join(r["id"] for r in result["indisponibles_pertinents"])
        print(f"\nPertinents mais indisponibles (non recommandés) : {ids}")
    measures = result.get("mesures_llm") or {}
    if any(measures.values()):
        print("\nMesures LLM (renvoyées par l'API Groq) :")
        for step, usage in measures.items():
            if usage:
                print(f"  {step:13}: {usage['latency_s']} s, tokens entrée={usage['prompt_tokens']}, "
                      f"sortie={usage['completion_tokens']}, total={usage['total_tokens']}"
                      f"{' (cache)' if usage['cached'] else ''}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    service = build_service(use_llm=not args.offline)
    try:
        result = (service.match if args.no_explain else service.recommend)(args.texte, args.lat, args.lng)
    except ValueError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_human(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
