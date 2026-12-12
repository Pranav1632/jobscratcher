"""Centralized configuration and environment validation for Talent Market Scout."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


class ConfigurationError(RuntimeError):
    """Raised when required runtime configuration or API credentials are missing."""


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with Phase 1 defaults."""

    google_api_key: str
    gemini_model: str
    openwebninja_api_key: str
    jsearch_endpoint: str
    jsearch_num_pages: int
    min_postings_threshold: int
    analysis_batch_size: int
    max_broaden_retries: int
    request_timeout_seconds: float


def _parse_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc
    if value < minimum:
        raise ConfigurationError(f"Environment variable {name} must be >= {minimum}, got {value}.")
    return value


def _parse_float(name: str, default: float, minimum: float = 1.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be a number, got {raw!r}.") from exc
    if value < minimum:
        raise ConfigurationError(f"Environment variable {name} must be >= {minimum}, got {value}.")
    return value


def get_settings(require_keys: bool = True) -> Settings:
    """Load settings from environment variables.

    Args:
        require_keys: If True, validate that API keys are configured and non-placeholder.
    """
    load_dotenv(override=False)

    google_api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    openwebninja_api_key = os.getenv("OPENWEBNINJA_API_KEY", "").strip()

    if require_keys:
        missing = []
        if not google_api_key or google_api_key.startswith("your_"):
            missing.append("GOOGLE_API_KEY")
        if not openwebninja_api_key or openwebninja_api_key.startswith("your_"):
            missing.append("OPENWEBNINJA_API_KEY")
        if missing:
            raise ConfigurationError(
                f"Missing required API key(s): {', '.join(missing)}. "
                "Copy .env.example to .env and set valid credentials."
            )

    return Settings(
        google_api_key=google_api_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        openwebninja_api_key=openwebninja_api_key,
        jsearch_endpoint=os.getenv(
            "JSEARCH_ENDPOINT", "https://api.openwebninja.com/jsearch/search"
        ).strip()
        or "https://api.openwebninja.com/jsearch/search",
        jsearch_num_pages=_parse_int("JSEARCH_NUM_PAGES", 1, minimum=1),
        min_postings_threshold=_parse_int("MIN_POSTINGS_THRESHOLD", 10, minimum=1),
        analysis_batch_size=_parse_int("ANALYSIS_BATCH_SIZE", 25, minimum=1),
        max_broaden_retries=_parse_int("MAX_BROADEN_RETRIES", 2, minimum=0),
        request_timeout_seconds=_parse_float("REQUEST_TIMEOUT_SECONDS", 20.0, minimum=1.0),
    )
