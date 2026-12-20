"""Petite API FastAPI. Lancement : uvicorn app.api:app --reload  puis http://127.0.0.1:8000/docs"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.service import default_service

app = FastAPI(title="Matchy+ — moteur de matching IA", version="1.0.0")


class MatchRequest(BaseModel):
    texte: str = Field(..., min_length=1, max_length=1000, examples=["il y a de l'eau partout dans ma cuisine"])
    lat: float = Field(..., ge=-90, le=90, examples=[35.846])
    lng: float = Field(..., ge=-180, le=180, examples=[10.606])
    explications: bool = Field(True, description="Générer les explications LLM (partie B).")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/match")
def match_endpoint(request: MatchRequest) -> dict[str, Any]:
    service = default_service()
    try:
        if request.explications:
            return service.recommend(request.texte, request.lat, request.lng)
        return service.match(request.texte, request.lat, request.lng)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
