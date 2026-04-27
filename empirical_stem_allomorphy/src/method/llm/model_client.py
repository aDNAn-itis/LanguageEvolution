"""Provider-neutral LLM API client helpers for segmentation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from urllib import error, parse, request

from .log_io import _to_float, _to_int


SUPPORTED_PROVIDERS: tuple[str, ...] = ("openrouter", "gemini", "anthropic", "openai")

DEFAULT_MODELS: Dict[str, str] = {
    "openrouter": "google/gemini-3-flash-preview",
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-sonnet-4-20250514",
    "openai": "gpt-4.1",
}

DEFAULT_BASE_URLS: Dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
}

API_KEY_ENV_VARS: Dict[str, tuple[str, ...]] = {
    "openrouter": ("OPENROUTER_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
}

MODEL_PRICE_FILE = Path(__file__).resolve().with_name("model_prices.json")


@dataclass
class LLMClient:
    """Simple HTTP client configuration for one LLM provider."""

    provider: str
    api_key: str
    base_url: str
    site_url: Optional[str] = None
    app_name: Optional[str] = None
    anthropic_version: str = "2023-06-01"
    timeout_seconds: float = 120.0
    # Gemini-only: thinking/reasoning token budget. 0 disables thinking (and
    # removes the ~3x thoughts-token output-rate bill), -1 lets the model
    # decide dynamically, a positive int caps thinking. None leaves the
    # parameter unset so the provider default applies.
    thinking_budget: Optional[int] = 0
    last_usage: Optional[Dict[str, Any]] = None
    last_response_payload: Optional[Dict[str, Any]] = None
    last_response_text: Optional[str] = None


def normalize_provider(provider: str) -> str:
    token = str(provider or "").strip().lower()
    if token not in SUPPORTED_PROVIDERS:
        supported = ", ".join(SUPPORTED_PROVIDERS)
        raise ValueError(f"Unsupported LLM provider '{provider}'. Supported: {supported}")
    return token


def default_model_for_provider(provider: str) -> str:
    """Return the default model slug for a provider."""
    return DEFAULT_MODELS[normalize_provider(provider)]


def _model_price_keys(provider: str, model_name: str) -> tuple[str, ...]:
    keys = [str(model_name or "").strip()]
    if provider == "gemini" and keys[0].startswith("models/"):
        keys.append(keys[0][len("models/") :])
    return tuple(key for key in keys if key)


def load_model_prices(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the JSON model pricing table."""
    resolved = (path or MODEL_PRICE_FILE).expanduser().resolve()
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse model pricing table {resolved}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Model pricing table is not a JSON object: {resolved}")
    return payload


def resolve_model_price(
    provider: str,
    model_name: str,
    *,
    path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Return the pricing entry for a provider/model pair, if known."""
    resolved_provider = normalize_provider(provider)
    payload = load_model_prices(path)
    models = payload.get("models")
    if not isinstance(models, dict):
        return None
    provider_models = models.get(resolved_provider)
    if not isinstance(provider_models, dict):
        return None

    for key in _model_price_keys(resolved_provider, model_name):
        entry = provider_models.get(key)
        if isinstance(entry, dict):
            return dict(entry)
    return None


def _env_first(names: Iterable[str]) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


def configure_llm_client(
    *,
    provider: str = "openrouter",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    site_url: Optional[str] = None,
    app_name: Optional[str] = None,
    anthropic_version: Optional[str] = None,
    timeout_seconds: float = 120.0,
    thinking_budget: Optional[int] = 0,
) -> LLMClient:
    """Configure a provider client with CLI/env settings."""
    resolved_provider = normalize_provider(provider)
    if api_key is None:
        api_key = _env_first(API_KEY_ENV_VARS[resolved_provider])
    if not api_key:
        env_names = " or ".join(API_KEY_ENV_VARS[resolved_provider])
        raise ValueError(
            f"{resolved_provider} API key not found. Set {env_names} or pass --api-key."
        )

    env_prefix = resolved_provider.upper()
    resolved_base_url = (
        base_url
        or os.getenv(f"{env_prefix}_BASE_URL")
        or DEFAULT_BASE_URLS[resolved_provider]
    ).strip()

    resolved_site_url = (site_url or os.getenv("OPENROUTER_SITE_URL") or "").strip() or None
    resolved_app_name = (app_name or os.getenv("OPENROUTER_APP_NAME") or "").strip() or None
    resolved_anthropic_version = (
        anthropic_version or os.getenv("ANTHROPIC_VERSION") or "2023-06-01"
    ).strip()

    return LLMClient(
        provider=resolved_provider,
        api_key=api_key,
        base_url=resolved_base_url,
        site_url=resolved_site_url,
        app_name=resolved_app_name,
        anthropic_version=resolved_anthropic_version,
        timeout_seconds=timeout_seconds,
        thinking_budget=thinking_budget,
    )


def _post_json(
    *,
    client: LLMClient,
    endpoint: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
) -> Dict[str, Any]:
    req = request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=client.timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{client.provider} API error ({exc.code}): {body[:500]}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Failed to reach {client.provider}: {exc.reason}") from exc

    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"{client.provider} response was not a JSON object")
    return parsed


def _normalize_usage(
    raw_usage: Any,
    *,
    prompt_key: str,
    completion_key: str,
    total_key: str,
    cost_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if not isinstance(raw_usage, dict):
        return None

    prompt_tokens = _to_int(raw_usage.get(prompt_key))
    completion_tokens = _to_int(raw_usage.get(completion_key))
    total_tokens = _to_int(raw_usage.get(total_key)) or prompt_tokens + completion_tokens
    cost = _to_float(raw_usage.get(cost_key)) if cost_key else 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost": cost,
        "raw_usage": raw_usage,
    }


def _extract_chat_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
        return "\n".join(parts)
    return ""


def _generate_openrouter_response(
    client: LLMClient,
    model_name: str,
    prompt: str,
    *,
    temperature: float,
    max_output_tokens: Optional[int],
) -> str:
    endpoint = f"{client.base_url.rstrip('/')}/chat/completions"
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    if max_output_tokens is not None:
        payload["max_tokens"] = max_output_tokens

    headers = {
        "Authorization": f"Bearer {client.api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if client.site_url:
        headers["HTTP-Referer"] = client.site_url
    if client.app_name:
        headers["X-Title"] = client.app_name

    parsed = _post_json(client=client, endpoint=endpoint, payload=payload, headers=headers)
    client.last_response_payload = parsed
    client.last_usage = _normalize_usage(
        parsed.get("usage"),
        prompt_key="prompt_tokens",
        completion_key="completion_tokens",
        total_key="total_tokens",
        cost_key="cost",
    )

    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("OpenRouter response missing choices")
    message = choices[0].get("message", {})
    if not isinstance(message, dict):
        raise RuntimeError("OpenRouter response missing assistant message")
    content = _extract_chat_message_content(message.get("content"))
    if not content.strip():
        raise RuntimeError("OpenRouter response had empty assistant content")
    client.last_response_text = content
    return content


def _generate_openai_response(
    client: LLMClient,
    model_name: str,
    prompt: str,
    *,
    temperature: float,
    max_output_tokens: Optional[int],
) -> str:
    endpoint = f"{client.base_url.rstrip('/')}/responses"
    payload: Dict[str, Any] = {
        "model": model_name,
        "input": prompt,
        "temperature": temperature,
    }
    if max_output_tokens is not None:
        payload["max_output_tokens"] = max_output_tokens
    headers = {
        "Authorization": f"Bearer {client.api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    parsed = _post_json(client=client, endpoint=endpoint, payload=payload, headers=headers)
    client.last_response_payload = parsed
    client.last_usage = _normalize_usage(
        parsed.get("usage"),
        prompt_key="input_tokens",
        completion_key="output_tokens",
        total_key="total_tokens",
    )

    content = _extract_openai_response_text(parsed)
    if not content.strip():
        raise RuntimeError("OpenAI response had empty output text")
    client.last_response_text = content
    return content


def _extract_openai_response_text(parsed: Dict[str, Any]) -> str:
    output_text = parsed.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    pieces: list[str] = []
    output = parsed.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content_items = item.get("content")
            if not isinstance(content_items, list):
                continue
            for content in content_items:
                if not isinstance(content, dict):
                    continue
                if content.get("type") in {"output_text", "text"}:
                    text = content.get("text")
                    if isinstance(text, str) and text:
                        pieces.append(text)
    return "\n".join(pieces)


def _generate_anthropic_response(
    client: LLMClient,
    model_name: str,
    prompt: str,
    *,
    temperature: float,
    max_output_tokens: Optional[int],
) -> str:
    endpoint = f"{client.base_url.rstrip('/')}/v1/messages"
    payload: Dict[str, Any] = {
        "model": model_name,
        "max_tokens": max_output_tokens or 4096,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {
        "x-api-key": client.api_key,
        "anthropic-version": client.anthropic_version,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    parsed = _post_json(client=client, endpoint=endpoint, payload=payload, headers=headers)
    client.last_response_payload = parsed
    client.last_usage = _normalize_usage(
        parsed.get("usage"),
        prompt_key="input_tokens",
        completion_key="output_tokens",
        total_key="total_tokens",
    )

    pieces: list[str] = []
    content = parsed.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str) and text:
                    pieces.append(text)
    text = "\n".join(pieces)
    if not text.strip():
        raise RuntimeError("Anthropic response had empty text content")
    client.last_response_text = text
    return text


def _generate_gemini_response(
    client: LLMClient,
    model_name: str,
    prompt: str,
    *,
    temperature: float,
    max_output_tokens: Optional[int],
) -> str:
    model_path = model_name if model_name.startswith("models/") else f"models/{model_name}"
    endpoint = f"{client.base_url.rstrip('/')}/{parse.quote(model_path, safe='/')}:generateContent"
    generation_config: Dict[str, Any] = {
        "temperature": temperature,
        "responseMimeType": "application/json",
    }
    if max_output_tokens is not None:
        generation_config["maxOutputTokens"] = max_output_tokens
    if client.thinking_budget is not None:
        generation_config["thinkingConfig"] = {"thinkingBudget": int(client.thinking_budget)}
    payload: Dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": generation_config,
    }
    headers = {
        "x-goog-api-key": client.api_key,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    parsed = _post_json(client=client, endpoint=endpoint, payload=payload, headers=headers)
    client.last_response_payload = parsed
    usage = _normalize_usage(
        parsed.get("usageMetadata"),
        prompt_key="promptTokenCount",
        completion_key="candidatesTokenCount",
        total_key="totalTokenCount",
    )
    # Gemini 2.x "thinking" models report hidden reasoning tokens separately as
    # `thoughtsTokenCount` but bill them at the output-token rate. Fold them
    # into completion_tokens so estimated cost matches the actual invoice.
    if usage is not None:
        thoughts = _to_int((usage.get("raw_usage") or {}).get("thoughtsTokenCount"))
        if thoughts:
            usage["completion_tokens"] = _to_int(usage.get("completion_tokens")) + thoughts
    client.last_usage = usage

    pieces: list[str] = []
    candidates = parsed.get("candidates")
    if isinstance(candidates, list) and candidates:
        content = candidates[0].get("content", {})
        if isinstance(content, dict):
            parts = content.get("parts")
            if isinstance(parts, list):
                for item in parts:
                    if not isinstance(item, dict):
                        continue
                    text = item.get("text")
                    if isinstance(text, str) and text:
                        pieces.append(text)
    text = "\n".join(pieces)
    if not text.strip():
        raise RuntimeError("Gemini response had empty candidate text")
    client.last_response_text = text
    return text


def generate_llm_response(
    client: LLMClient,
    model_name: str,
    prompt: str,
    *,
    temperature: float = 0.0,
    max_output_tokens: Optional[int] = None,
) -> str:
    """Call the configured provider and return assistant text."""
    client.last_usage = None
    client.last_response_payload = None
    client.last_response_text = None

    if client.provider == "openrouter":
        return _generate_openrouter_response(
            client,
            model_name,
            prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
    if client.provider == "openai":
        return _generate_openai_response(
            client,
            model_name,
            prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
    if client.provider == "anthropic":
        return _generate_anthropic_response(
            client,
            model_name,
            prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
    if client.provider == "gemini":
        return _generate_gemini_response(
            client,
            model_name,
            prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
    raise ValueError(f"Unsupported LLM provider: {client.provider}")
