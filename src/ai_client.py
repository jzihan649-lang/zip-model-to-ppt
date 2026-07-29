from __future__ import annotations

import json
import os

from openai import OpenAI


PROVIDER_PREFIX = {
    "openai": "OPENAI",
    "groq": "GROQ",
    "ark": "ARK",
    "minimax": "MINIMAX",
    "deepseek": "DEEPSEEK",
    "custom": "CUSTOM",
}


DEFAULT_BASE_URL = {
    "groq": "https://api.groq.com/openai/v1",
    "ark": "https://ark.cn-beijing.volces.com/api/v3",
    "deepseek": "https://api.deepseek.com",
}


DEFAULT_MODEL = {
    "openai": "gpt-4.1-mini",
    "groq": "llama-3.1-8b-instant",
    "deepseek": "deepseek-v4-flash",
}


def normalize_provider(provider: str | None) -> str:
    value = (provider or "openai").strip().lower()
    return value if value in PROVIDER_PREFIX else "custom"


def provider_prefix(provider: str | None) -> str:
    return PROVIDER_PREFIX[normalize_provider(provider)]


def default_model(provider: str | None) -> str:
    provider = normalize_provider(provider)
    prefix = provider_prefix(provider)
    return os.getenv(f"{prefix}_MODEL", DEFAULT_MODEL.get(provider, ""))


def provider_api_key(provider: str | None) -> str:
    return os.getenv(f"{provider_prefix(provider)}_API_KEY", "").strip()


def provider_base_url(provider: str | None) -> str:
    provider = normalize_provider(provider)
    prefix = provider_prefix(provider)
    return os.getenv(f"{prefix}_BASE_URL", DEFAULT_BASE_URL.get(provider, "")).strip()


def build_openai_client(provider: str | None, timeout: float) -> OpenAI:
    provider = normalize_provider(provider)
    api_key = provider_api_key(provider)
    if not api_key:
        raise RuntimeError(f"缺少 {provider_prefix(provider)}_API_KEY，请在网页或 .env 中配置。")

    kwargs = {"api_key": api_key, "timeout": timeout}
    base_url = provider_base_url(provider)
    if base_url:
        kwargs["base_url"] = base_url

    headers = provider_headers(provider)
    if headers:
        kwargs["default_headers"] = headers
    return OpenAI(**kwargs)


def provider_headers(provider: str | None) -> dict[str, str]:
    raw = os.getenv(f"{provider_prefix(provider)}_HEADERS_JSON", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{provider_prefix(provider)}_HEADERS_JSON 不是合法 JSON：{exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"{provider_prefix(provider)}_HEADERS_JSON 必须是 JSON object。")
    return {str(key): str(value) for key, value in parsed.items() if str(key).strip()}
