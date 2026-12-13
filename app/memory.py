"""Long-term memory store helpers using LangGraph Store (cross-run user preferences)."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_config, get_store
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

_DEFAULT_STORE = InMemoryStore()
_NAMESPACE_PREFIX = "recruiter_prefs"


def get_default_store() -> InMemoryStore:
    """Return the shared process-wide LangGraph InMemoryStore instance."""
    return _DEFAULT_STORE


def resolve_runtime_store(store: BaseStore | None = None) -> BaseStore | None:
    """Resolve active LangGraph Store via runtime context, falling back cleanly."""
    if store is not None:
        return store
    try:
        active = get_store()
        if active is not None:
            return active
    except Exception:
        return None
    return None


def resolve_user_id(state: dict[str, Any] | None = None, config: RunnableConfig | None = None) -> str:
    """Resolve user identifier from explicit config, LangGraph runtime config, or state."""
    cfg = config
    if cfg is None:
        try:
            cfg = get_config()
        except Exception:
            cfg = None
    if cfg and isinstance(cfg, dict):
        uid = (cfg.get("configurable") or {}).get("user_id")
        if uid and str(uid).strip():
            return str(uid).strip()
    if state and state.get("user_id") and str(state["user_id"]).strip():
        return str(state["user_id"]).strip()
    return "default"


def load_user_preferences(store: BaseStore | None, user_id: str) -> dict[str, Any]:
    """Read saved long-term preferences (currency, work_mode, experience, startups) from LangGraph Store."""
    active_store = resolve_runtime_store(store)
    if active_store is None:
        return {}
    uid = (user_id or "default").strip() or "default"
    try:
        item = active_store.get((_NAMESPACE_PREFIX, uid), "profile")
        if item and isinstance(item.value, dict):
            return dict(item.value)
    except Exception:
        return {}
    return {}


def save_user_preferences(
    store: BaseStore | None,
    user_id: str,
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Merge and persist user preferences into LangGraph Store across runs."""
    active_store = resolve_runtime_store(store)
    if active_store is None:
        return {}
    uid = (user_id or "default").strip() or "default"
    existing = load_user_preferences(active_store, uid)
    merged = dict(existing)

    for key in ("preferred_currency", "preferred_work_mode", "preferred_experience"):
        val = updates.get(key)
        if isinstance(val, str) and val.strip():
            merged[key] = val.strip()

    if "include_startups" in updates and updates["include_startups"] is not None:
        merged["include_startups"] = bool(updates["include_startups"])

    role_entry = updates.get("recent_role")
    if isinstance(role_entry, str) and role_entry.strip():
        history = [str(r) for r in (merged.get("recent_roles") or []) if str(r).strip()]
        clean_role = role_entry.strip()
        history = [clean_role] + [r for r in history if r.lower() != clean_role.lower()]
        merged["recent_roles"] = history[:5]

    active_store.put((_NAMESPACE_PREFIX, uid), "profile", merged)
    return merged


def clear_user_preferences(store: BaseStore | None, user_id: str) -> None:
    """Delete saved preferences for a user from LangGraph Store."""
    active_store = resolve_runtime_store(store)
    if active_store is None:
        return
    uid = (user_id or "default").strip() or "default"
    try:
        active_store.delete((_NAMESPACE_PREFIX, uid), "profile")
    except Exception:
        return
