"""Client LLM : appel Groq en mode JSON, avec délai d'attente, reprises et cache disque.

Le reste du code ne dépend que de l'interface `LLMClient` (méthode `complete_json`),
ce qui permet de remplacer Groq par un faux client dans les tests.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Protocol

from app.models import LLMResponse, LLMUsage


class LLMError(RuntimeError):
    """Échec d'un appel LLM (réseau, délai dépassé, quota, réponse illisible...)."""


class LLMClient(Protocol):
    model: str

    def complete_json(
        self, system_prompt: str, user_prompt: str, *, temperature: float = 0.0, max_tokens: int = 1024
    ) -> LLMResponse: ...


def parse_json_object(text: str) -> dict[str, Any]:
    """Lit un objet JSON dans le texte renvoyé par le modèle (tolère du texte autour)."""
    text = (text or "").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise LLMError("La réponse du LLM ne contient pas de JSON.") from None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise LLMError(f"JSON invalide renvoyé par le LLM : {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("Le LLM devait renvoyer un objet JSON.")
    return data


class JsonFileCache:
    """Cache clé -> réponse, persisté dans un fichier JSON (évite de repayer un appel identique)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {}
        if path.exists():
            try:
                self._data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self._data = {}  # cache corrompu : on repart de zéro

    @staticmethod
    def make_key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        return self._data.get(key)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self._data, ensure_ascii=False, indent=1), encoding="utf-8")
            except OSError:
                pass  # le cache est une optimisation : une erreur d'écriture n'est pas bloquante


def _read_usage(raw_usage: Any, model: str, latency_s: float) -> LLMUsage:
    """Extrait les compteurs de tokens renvoyés par l'API (None si absents)."""
    details = getattr(raw_usage, "completion_tokens_details", None)
    return LLMUsage(
        model=model,
        latency_s=round(latency_s, 3),
        prompt_tokens=getattr(raw_usage, "prompt_tokens", None),
        completion_tokens=getattr(raw_usage, "completion_tokens", None),
        total_tokens=getattr(raw_usage, "total_tokens", None),
        reasoning_tokens=getattr(details, "reasoning_tokens", None) if details else None,
    )


class GroqLLMClient:
    """Implémentation de LLMClient avec le SDK officiel `groq`."""

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-20b",
        timeout_s: float = 20.0,
        max_retries: int = 2,
        reasoning_effort: str = "low",
        cache: JsonFileCache | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("GROQ_API_KEY manquante.")
        from groq import Groq  # import local : les tests n'ont pas besoin du SDK

        # max_retries : le SDK réessaie automatiquement (avec attente) sur 429, 5xx et erreurs réseau.
        self._client = Groq(api_key=api_key, timeout=timeout_s, max_retries=max_retries)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.cache = cache

    def _extra_params(self) -> dict[str, Any]:
        # Les modèles gpt-oss « raisonnent » avant de répondre : un effort faible suffit pour
        # une classification et réduit le temps et les tokens. (Le raisonnement est renvoyé dans
        # un champ séparé, le champ `content` ne contient que le JSON final.)
        if "gpt-oss" in self.model and self.reasoning_effort:
            return {"reasoning_effort": self.reasoning_effort}
        return {}

    def complete_json(
        self, system_prompt: str, user_prompt: str, *, temperature: float = 0.0, max_tokens: int = 1024
    ) -> LLMResponse:
        cache_key = JsonFileCache.make_key(self.model, system_prompt, user_prompt, str(temperature))
        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached:
                usage = LLMUsage(**{**cached["usage"], "cached": True})
                return LLMResponse(content=cached["content"], usage=usage)

        import groq

        started = time.perf_counter()
        try:
            completion = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_completion_tokens=max_tokens,
                response_format={"type": "json_object"},
                **self._extra_params(),
            )
        except groq.RateLimitError as exc:
            raise LLMError("Limite de requêtes Groq atteinte (429).") from exc
        except groq.APITimeoutError as exc:
            raise LLMError("Délai d'attente dépassé lors de l'appel à Groq.") from exc
        except groq.APIConnectionError as exc:
            raise LLMError("Impossible de joindre l'API Groq (réseau).") from exc
        except groq.APIStatusError as exc:
            raise LLMError(f"Erreur API Groq ({exc.status_code}) : {exc.message}") from exc
        latency_s = time.perf_counter() - started

        if not completion.choices:
            raise LLMError("Réponse Groq vide.")
        content = parse_json_object(completion.choices[0].message.content or "")
        usage = _read_usage(completion.usage, self.model, latency_s)
        if self.cache is not None:
            self.cache.set(cache_key, {"content": content, "usage": usage.to_dict()})
        return LLMResponse(content=content, usage=usage)
