"""Centralized configuration and environment validation for Talent Market Scout."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


class ConfigurationError(RuntimeError):
    """Raised when required runtime configuration or API credentials are missing."""


def _clean_optional_key(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val or val.startswith("your_"):
        return ""
    return val


def _parse_fallback_keys(primary: str) -> tuple[str, ...]:
    """Collect deduplicated fallback Gemini API keys from GOOGLE_API_KEY_FALLBACK and GOOGLE_API_KEYS_FALLBACK."""
    seen: list[str] = []
    for var_name in ("GOOGLE_API_KEY_FALLBACK", "GOOGLE_API_KEYS_FALLBACK"):
        raw = os.getenv(var_name, "")
        for part in raw.split(","):
            k = part.strip()
            if not k or k.startswith("your_") or k == primary or k in seen:
                continue
            seen.append(k)
    return tuple(seen)


def _parse_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None:
        return default
    if not raw.strip():
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    google_api_key: str
    google_api_key_fallback: str
    gemini_model: str
    gemini_fallback_model: str
    gemini_embedding_model: str
    enable_embeddings: bool
    openwebninja_api_key: str
    jsearch_endpoint: str
    jsearch_num_pages: int
    min_postings_threshold: int
    analysis_batch_size: int
    max_broaden_retries: int
    request_timeout_seconds: float
    # Optional fallback & research keys
    google_api_fallback_keys: tuple[str, ...] = ()
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    tavily_api_key: str = ""
    exa_api_key: str = ""
    # Persistence & Jobs API Cache
    checkpoint_backend: str = "sqlite"
    sqlite_db_path: str = ".data/scout.db"
    postgres_uri: str = ""
    jobs_cache_enabled: bool = True
    jobs_cache_ttl_seconds: int = 86400
    # Native public ATS connectors (Greenhouse / Lever / Ashby)
    enable_ats_connectors: bool = True
    ats_greenhouse_boards: tuple[str, ...] = ("figma", "anthropic", "vercel", "razorpay", "scaleai")
    ats_lever_boards: tuple[str, ...] = ("postman", "plaid")
    ats_ashby_boards: tuple[str, ...] = ("openai", "linear", "ramp", "replit")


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


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def get_settings(require_keys: bool = True) -> Settings:
    """Load settings from environment variables.

    Args:
        require_keys: If True, validate that primary API keys are configured and non-placeholder.
    """
    load_dotenv(override=False)

    google_api_key = _clean_optional_key("GOOGLE_API_KEY")
    fallback_keys = _parse_fallback_keys(google_api_key)
    google_api_key_fallback = fallback_keys[0] if fallback_keys else ""
    openwebninja_api_key = _clean_optional_key("OPENWEBNINJA_API_KEY")
    adzuna_app_id = _clean_optional_key("ADZUNA_APP_ID")
    adzuna_app_key = _clean_optional_key("ADZUNA_APP_KEY")

    if require_keys:
        missing = []
        if not google_api_key and not fallback_keys:
            missing.append("GOOGLE_API_KEY")
        if not openwebninja_api_key and not (adzuna_app_id and adzuna_app_key):
            missing.append("OPENWEBNINJA_API_KEY")
        if missing:
            raise ConfigurationError(
                f"Missing required API key(s): {', '.join(missing)}. "
                "Copy .env.example to .env and set valid credentials."
            )

    effective_primary_google = google_api_key or google_api_key_fallback
    effective_fallbacks = tuple(k for k in fallback_keys if k != effective_primary_google)

    return Settings(
        google_api_key=effective_primary_google,
        google_api_key_fallback=effective_fallbacks[0] if effective_fallbacks else google_api_key_fallback,
        google_api_fallback_keys=effective_fallbacks,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        gemini_fallback_model=(
            os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash").strip()
            or "gemini-3.8-flash"
        ),
        gemini_embedding_model=(
            os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001").strip()
            or "models/gemini-embedding-001"
        ),
        enable_embeddings=_parse_bool("ENABLE_EMBEDDINGS", True),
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
        adzuna_app_id=adzuna_app_id,
        adzuna_app_key=adzuna_app_key,
        tavily_api_key=_clean_optional_key("TAVILY_API_KEY"),
        exa_api_key=_clean_optional_key("EXA_API_KEY"),
        checkpoint_backend=(
            os.getenv("CHECKPOINT_BACKEND", "sqlite").strip().lower() or "sqlite"
        ),
        sqlite_db_path=(
            os.getenv("SQLITE_DB_PATH", ".data/scout.db").strip() or ".data/scout.db"
        ),
        postgres_uri=_clean_optional_key("POSTGRES_URI"),
        jobs_cache_enabled=_parse_bool("JOBS_CACHE_ENABLED", True),
        jobs_cache_ttl_seconds=_parse_int("JOBS_CACHE_TTL_SECONDS", 86400, minimum=0),
        enable_ats_connectors=_parse_bool("ENABLE_ATS_CONNECTORS", True),
        ats_greenhouse_boards=_parse_csv(
            "ATS_GREENHOUSE_BOARDS", ("figma", "anthropic", "vercel", "razorpay", "scaleai")
        ),
        ats_lever_boards=_parse_csv("ATS_LEVER_BOARDS", ("postman", "plaid")),
        ats_ashby_boards=_parse_csv("ATS_ASHBY_BOARDS", ("openai", "linear", "ramp", "replit")),
    )
