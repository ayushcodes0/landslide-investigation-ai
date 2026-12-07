"""Thin, provider-agnostic wrapper around an OpenAI-compatible chat API.

The whole application is designed to run in two modes:

* **API Mode**   - an OpenAI-compatible key is configured, so real LLM calls are
  made for semantic chunking, summarisation, reference-object reasoning and
  LLM-as-a-judge evaluation (this reproduces the research paper).
* **Local Mode** - no key is configured. Every LLM-dependent step falls back to
  a *deterministic, rule-based* implementation. These fallbacks are real
  algorithms, never canned output, and every result they produce is tagged
  ``engine="deterministic"`` so the UI can label it honestly.

Nothing in this module ever fabricates an LLM response.
"""
from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Raised when an LLM call is attempted without a configured provider."""


@dataclass
class LLMResponse:
    """A single LLM completion plus bookkeeping used by the UI and reports."""

    text: str
    model: str
    ok: bool = True
    error: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def _extract_json(text: str) -> Any:
    """Best-effort JSON extraction from an LLM response.

    Handles fenced code blocks and leading/trailing prose, which smaller models
    emit even when told not to.
    """
    if text is None:
        raise ValueError("empty response")
    cleaned = text.strip()

    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fall back to the outermost JSON object/array in the string.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = cleaned.find(opener)
        end = cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"could not parse JSON from model output: {cleaned[:200]!r}")


class LLMClient:
    """Chat / vision client for any OpenAI-compatible endpoint."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = None
        self._last_error: str | None = None

    # ------------------------------------------------------------------ #
    # Availability
    # ------------------------------------------------------------------ #
    @property
    def available(self) -> bool:
        return self.settings.llm_available

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.available:
            raise LLMUnavailableError(
                "No OPENAI_API_KEY configured. The system is running in Local Mode."
            )
        from openai import OpenAI

        self._client = OpenAI(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.openai_base_url or None,
            timeout=self.settings.llm_timeout_s,
        )
        return self._client

    # ------------------------------------------------------------------ #
    # Text chat
    # ------------------------------------------------------------------ #
    def chat(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        model: str | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Single-turn chat completion. Never raises on API failure."""
        mdl = model or self.settings.llm_model
        temp = self.settings.summary_temperature if temperature is None else temperature
        try:
            client = self._get_client()
            kwargs: dict[str, Any] = {
                "model": mdl,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": temp,
            }
            if max_tokens:
                kwargs["max_tokens"] = max_tokens
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            usage = getattr(resp, "usage", None)
            return LLMResponse(
                text=resp.choices[0].message.content or "",
                model=mdl,
                ok=True,
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI, not swallowed
            self._last_error = str(exc)
            logger.warning("LLM call failed: %s", exc)
            return LLMResponse(text="", model=mdl, ok=False, error=str(exc))

    def chat_json(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        model: str | None = None,
    ) -> tuple[Any | None, LLMResponse]:
        """Chat completion whose output is parsed as JSON."""
        resp = self.chat(system, user, temperature=temperature, model=model, json_mode=True)
        if not resp.ok:
            return None, resp
        try:
            return _extract_json(resp.text), resp
        except ValueError as exc:
            resp.ok = False
            resp.error = f"JSON parse failure: {exc}"
            return None, resp

    # ------------------------------------------------------------------ #
    # Vision (multimodal)
    # ------------------------------------------------------------------ #
    @staticmethod
    def encode_image(path: str | Path) -> str:
        """Return a base64 data URI for a local image file."""
        path = Path(path)
        suffix = path.suffix.lower().lstrip(".") or "jpeg"
        mime = {"jpg": "jpeg", "jpe": "jpeg"}.get(suffix, suffix)
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/{mime};base64,{data}"

    def vision_json(
        self,
        system: str,
        user: str,
        image_path: str | Path,
        *,
        temperature: float | None = None,
        model: str | None = None,
    ) -> tuple[Any | None, LLMResponse]:
        """Multimodal chat call that returns parsed JSON.

        Used for the chain-of-thought reference-object identification described
        in Section 3.2.2 of the paper.
        """
        mdl = model or self.settings.vision_model
        temp = self.settings.ensemble_temperature if temperature is None else temperature
        try:
            client = self._get_client()
            resp = client.chat.completions.create(
                model=mdl,
                messages=[
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user},
                            {
                                "type": "image_url",
                                "image_url": {"url": self.encode_image(image_path)},
                            },
                        ],
                    },
                ],
                temperature=temp,
                response_format={"type": "json_object"},
            )
            text = resp.choices[0].message.content or ""
            return _extract_json(text), LLMResponse(text=text, model=mdl, ok=True)
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
            logger.warning("Vision LLM call failed: %s", exc)
            return None, LLMResponse(text="", model=mdl, ok=False, error=str(exc))


_CLIENT: LLMClient | None = None


def get_llm_client(refresh: bool = False) -> LLMClient:
    global _CLIENT
    if _CLIENT is None or refresh:
        _CLIENT = LLMClient()
    return _CLIENT
