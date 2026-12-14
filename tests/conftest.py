"""Pytest fixtures ensuring isolated persistence, cache, and ATS settings per test."""

from __future__ import annotations

import pytest

from app.cache import reset_jobs_cache
from app.persistence import reset_persistence_caches


@pytest.fixture(autouse=True)
def _isolate_runtime_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHECKPOINT_BACKEND", "memory")
    monkeypatch.setenv("JOBS_CACHE_ENABLED", "false")
    monkeypatch.setenv("ENABLE_ATS_CONNECTORS", "false")
    monkeypatch.setenv("GOOGLE_API_KEYS_FALLBACK", "")
    reset_persistence_caches()
    reset_jobs_cache()
    yield
    reset_persistence_caches()
    reset_jobs_cache()
