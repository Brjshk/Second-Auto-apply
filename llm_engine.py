from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


def _post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_s: int = 90) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    for k, v in headers.items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _extract_json_object(text: str) -> Dict[str, Any]:
    """
    Best-effort: if model wrapped JSON in prose/code-fences, extract the first {...} block.
    """
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return json.loads(text)

    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object start found")
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("No complete JSON object found")


class LLMEngine:
    """
    OpenAI-compatible chat.completions client (stdlib-only HTTP).

    Required env:
      - OPENAI_API_KEY
    Optional env:
      - OPENAI_BASE_URL (default: https://api.openai.com/v1)
      - OPENAI_MODEL (default: gpt-4o-mini)
    """

    def __init__(self) -> None:
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if not self.api_key:
            raise RuntimeError("Missing OPENAI_API_KEY environment variable.")

    def chat_json(
        self,
        *,
        system: str,
        user: str,
        schema: Type[T],
        max_output_tokens: int = 1200,
        temperature: float = 0.2,
        retry_once_on_validation_error: bool = True,
    ) -> Tuple[T, Dict[str, Any]]:
        """
        Returns (pydantic_model, usage_dict).
        Retries once if JSON parse / validation fails.
        """

        def _call(extra_instruction: Optional[str]) -> Tuple[Optional[T], Dict[str, Any], Optional[str]]:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            if extra_instruction:
                messages.append({"role": "user", "content": extra_instruction})

            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_output_tokens,
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
            t0 = time.time()
            resp = _post_json(f"{self.base_url}/chat/completions", headers, payload)
            _ = time.time() - t0

            usage = resp.get("usage", {}) if isinstance(resp, dict) else {}
            content = (
                (((resp.get("choices") or [{}])[0]).get("message") or {}).get("content")  # type: ignore[union-attr]
                if isinstance(resp, dict)
                else None
            )
            if not content:
                return None, usage, None

            try:
                obj = _extract_json_object(content)
                return schema.model_validate(obj), usage, content
            except (json.JSONDecodeError, ValidationError, ValueError):
                return None, usage, content

        result, usage1, raw1 = _call(None)
        if result is not None:
            return result, usage1

        if not retry_once_on_validation_error:
            raise RuntimeError(f"LLM output failed validation. Raw: {raw1}")

        extra = (
            "Your previous response did not validate. "
            "Respond again with ONLY a single valid JSON object matching the required schema. "
            "No markdown, no code fences, no extra keys unless allowed by schema."
        )
        result2, usage2, raw2 = _call(extra)
        if result2 is not None:
            return result2, usage2

        raise RuntimeError(f"LLM output failed validation twice. Raw: {raw2}")

    def chat_json_object(
        self,
        *,
        system: str,
        user: str,
        max_output_tokens: int = 1200,
        temperature: float = 0.2,
        retry_once_on_parse_error: bool = True,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Returns (json_object, usage_dict).
        Best-effort JSON extraction, no schema validation.
        Retries once if JSON parsing fails.
        """

        def _call(extra_instruction: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], Optional[str]]:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            if extra_instruction:
                messages.append({"role": "user", "content": extra_instruction})

            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_output_tokens,
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
            resp = _post_json(f"{self.base_url}/chat/completions", headers, payload)
            usage = resp.get("usage", {}) if isinstance(resp, dict) else {}
            content = (
                (((resp.get("choices") or [{}])[0]).get("message") or {}).get("content")  # type: ignore[union-attr]
                if isinstance(resp, dict)
                else None
            )
            if not content:
                return None, usage, None
            try:
                return _extract_json_object(content), usage, content
            except (json.JSONDecodeError, ValueError):
                return None, usage, content

        obj, usage1, raw1 = _call(None)
        if obj is not None:
            return obj, usage1

        if not retry_once_on_parse_error:
            raise RuntimeError(f"LLM output was not valid JSON. Raw: {raw1}")

        extra = (
            "Your previous response was not valid JSON. "
            "Respond again with ONLY a single valid JSON object (no markdown, no code fences)."
        )
        obj2, usage2, raw2 = _call(extra)
        if obj2 is not None:
            return obj2, usage2

        raise RuntimeError(f"LLM output was not valid JSON twice. Raw: {raw2}")

