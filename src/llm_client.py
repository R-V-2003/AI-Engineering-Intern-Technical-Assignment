"""Multi-provider LLM client with native structured JSON output."""

from __future__ import annotations

import json
import re
import time
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel

from src.config import Settings


T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    """Protocol implemented by all supported LLM backends."""

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        ...

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.0,
    ) -> T:
        ...


class GeminiClient:
    """Google Gemini client using the official ``google-genai`` SDK."""

    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Set it in your .env file or environment.")
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        from google.genai import types

        resp = self._client.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        return (resp.text or "").strip()

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.0,
    ) -> T:
        from google.genai import types

        resp = self._client.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )
        if getattr(resp, "parsed", None) is not None and isinstance(resp.parsed, schema):
            return resp.parsed
        return parse_json_into_model(resp.text or "{}", schema)


class OpenAICompatibleClient:
    """REST client for OpenAI, Groq, and Ollama chat-completion endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        supports_json_mode: bool = True,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._supports_json_mode = supports_json_mode

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        payload: dict[str, object] = {
            "model": self._model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = self._post_chat(payload)
        return data["choices"][0]["message"]["content"].strip()

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.0,
    ) -> T:
        schema_hint = json.dumps(schema.model_json_schema(), indent=2)
        strict_system = (
            f"{system_prompt}\n\n"
            f"You MUST respond with a single valid JSON object matching this schema:\n{schema_hint}"
        )
        payload: dict[str, object] = {
            "model": self._model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": strict_system},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self._supports_json_mode:
            payload["response_format"] = {"type": "json_object"}

        data = self._post_chat(payload)
        raw = data["choices"][0]["message"]["content"]
        return parse_json_into_model(raw, schema)

    def _post_chat(self, payload: dict[str, object]) -> dict:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        url = f"{self._base_url}/chat/completions"
        with httpx.Client(timeout=60.0) as client:
            for attempt in range(4):
                response = client.post(url, headers=headers, json=payload)
                if response.status_code == 429 and attempt < 3:
                    wait_sec = _extract_retry_seconds(response)
                    time.sleep(wait_sec)
                    continue
                if response.is_error:
                    raise RuntimeError(
                        f"LLM API error ({response.status_code}) at {url}: {response.text}"
                    )
                return response.json()
        raise RuntimeError(f"LLM API rate-limited after retries at {url}.")


def _extract_retry_seconds(response: httpx.Response) -> float:
    """Determine polite backoff duration from Retry-After header or error body."""
    header_val = response.headers.get("retry-after")
    if header_val:
        try:
            return min(30.0, max(1.0, float(header_val)))
        except ValueError:
            pass
    match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", response.text, flags=re.IGNORECASE)
    if match:
        return min(30.0, float(match.group(1)) + 0.5)
    return 5.0


def parse_json_into_model(raw_text: str, schema: type[T]) -> T:
    """Extract JSON from an LLM response (handling optional markdown code fences) and validate."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return schema.model_validate_json(cleaned)


def create_llm_client(settings: Settings) -> LLMClient:
    """Instantiate the configured LLM client from Settings."""
    provider = settings.llm_provider
    if provider == "gemini":
        return GeminiClient(api_key=settings.gemini_api_key, model=settings.gemini_model)
    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is missing. Set it in your .env file or environment.")
        return OpenAICompatibleClient(
            base_url="https://api.openai.com/v1",
            model=settings.openai_model,
            api_key=settings.openai_api_key,
        )
    if provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is missing. Set it in your .env file or environment.")
        return OpenAICompatibleClient(
            base_url="https://api.groq.com/openai/v1",
            model=settings.groq_model,
            api_key=settings.groq_api_key,
        )
    if provider == "ollama":
        return OpenAICompatibleClient(
            base_url=f"{settings.ollama_base_url}/v1",
            model=settings.ollama_model,
            api_key="ollama",
        )
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. Choose from: gemini, openai, groq, ollama."
    )
