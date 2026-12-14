"""SQLite-backed response cache for Jobs & Market API calls (TTL-aware)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from app.config import get_settings


class JobsResponseCache:
    """Thread-safe SQLite response cache keyed by provider and canonical query params."""

    def __init__(self, db_path: str = ".data/scout.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    cached_at REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def make_key(provider: str, params: dict[str, Any]) -> str:
        canonical = json.dumps({"provider": provider, "params": params}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, provider: str, params: dict[str, Any], ttl_seconds: int) -> dict[str, Any] | None:
        if ttl_seconds <= 0:
            return None
        key = self.make_key(provider, params)
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json, cached_at FROM api_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            payload_raw, cached_at = row
            if (now - float(cached_at)) > ttl_seconds:
                self._conn.execute("DELETE FROM api_cache WHERE cache_key = ?", (key,))
                self._conn.commit()
                return None
        try:
            data = json.loads(payload_raw)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def set(self, provider: str, params: dict[str, Any], payload: dict[str, Any]) -> None:
        key = self.make_key(provider, params)
        params_json = json.dumps(params, sort_keys=True)
        payload_json = json.dumps(payload)
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO api_cache (cache_key, provider, params_json, payload_json, cached_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, provider, params_json, payload_json, now),
            )
            self._conn.commit()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM api_cache").fetchone()[0]
            by_provider = self._conn.execute(
                "SELECT provider, COUNT(*) FROM api_cache GROUP BY provider"
            ).fetchall()
        return {
            "total_entries": int(total),
            "by_provider": {str(p): int(c) for p, c in by_provider},
        }

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM api_cache")
            self._conn.commit()


_CACHE_BY_PATH: dict[str, JobsResponseCache] = {}
_CACHE_LOCK = threading.RLock()


def get_jobs_cache(db_path: str | None = None) -> JobsResponseCache:
    """Return a shared SQLite JobsResponseCache instance for the configured DB path."""
    target = (db_path or get_settings(require_keys=False).sqlite_db_path).strip() or ".data/scout.db"
    with _CACHE_LOCK:
        if target not in _CACHE_BY_PATH:
            _CACHE_BY_PATH[target] = JobsResponseCache(target)
        return _CACHE_BY_PATH[target]


def reset_jobs_cache() -> None:
    """Close and clear cached JobsResponseCache handles (primarily for tests)."""
    with _CACHE_LOCK:
        for cache in _CACHE_BY_PATH.values():
            cache.close()
        _CACHE_BY_PATH.clear()
