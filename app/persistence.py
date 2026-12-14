"""Durable SQLite / Memory / Postgres persistence for LangGraph Checkpointer & Store."""

from __future__ import annotations

import asyncio
import json
import random
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    SerializerProtocol,
    WRITES_IDX_MAP,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.memory import MemorySaver, writes_sort_key
from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
)
from langgraph.store.memory import InMemoryStore

from app.config import ConfigurationError, Settings, get_settings


def _ensure_parent_dir(db_path: str) -> Path:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class SqliteCheckpointSaver(BaseCheckpointSaver[str]):
    """Thread-safe SQLite LangGraph Checkpointer preserving paused HITL runs across restarts."""

    def __init__(self, db_path: str = ".data/scout.db", *, serde: SerializerProtocol | None = None) -> None:
        super().__init__(serde=serde)
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            _ensure_parent_dir(self.db_path)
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
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT NOT NULL,
                    checkpoint BLOB NOT NULL,
                    metadata_type TEXT NOT NULL,
                    metadata BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoint_blobs (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    channel TEXT NOT NULL,
                    version TEXT NOT NULL,
                    type TEXT NOT NULL,
                    blob BLOB,
                    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoint_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT NOT NULL,
                    value BLOB NOT NULL,
                    task_path TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(str(current).split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"

    def _load_blobs(
        self, thread_id: str, checkpoint_ns: str, versions: ChannelVersions
    ) -> dict[str, Any]:
        if not versions:
            return {}
        result: dict[str, Any] = {}
        with self._lock:
            for k, ver in versions.items():
                row = self._conn.execute(
                    """
                    SELECT type, blob FROM checkpoint_blobs
                    WHERE thread_id = ? AND checkpoint_ns = ? AND channel = ? AND version = ?
                    """,
                    (thread_id, checkpoint_ns, k, str(ver)),
                ).fetchone()
                if not row:
                    continue
                b_type, b_data = row
                if b_type == "empty":
                    continue
                result[k] = self.serde.loads_typed((b_type, b_data))
        return result

    def _ordered_writes(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> list[tuple[str, str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT task_id, idx, channel, type, value, task_path
                FROM checkpoint_writes
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                """,
                (thread_id, checkpoint_ns, checkpoint_id),
            ).fetchall()
        sorted_rows = sorted(
            rows,
            key=lambda r: writes_sort_key(r[5], r[0], r[1]),
        )
        return [
            (r[0], r[2], self.serde.loads_typed((r[3], r[4])))
            for r in sorted_rows
        ]

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)

        with self._lock:
            if checkpoint_id:
                row = self._conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()

        if not row:
            return None

        cp_id, parent_cp_id, cp_type, cp_blob, meta_type, meta_blob = row
        checkpoint_: Checkpoint = self.serde.loads_typed((cp_type, cp_blob))
        metadata = self.serde.loads_typed((meta_type, meta_blob))
        channel_values = self._load_blobs(
            thread_id, checkpoint_ns, checkpoint_["channel_versions"]
        )
        pending_writes = self._ordered_writes(thread_id, checkpoint_ns, cp_id)
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": cp_id,
                }
            },
            checkpoint={**checkpoint_, "channel_values": channel_values},
            metadata=metadata,
            pending_writes=pending_writes,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": parent_cp_id,
                    }
                }
                if parent_cp_id
                else None
            ),
        )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")
        values: dict[str, Any] = c.pop("channel_values")  # type: ignore[misc]

        cp_type, cp_blob = self.serde.dumps_typed(c)
        meta_type, meta_blob = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata)
        )

        with self._lock:
            for k, v in new_versions.items():
                b_type, b_data = (
                    self.serde.dumps_typed(values[k]) if k in values else ("empty", b"")
                )
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoint_blobs
                    (thread_id, checkpoint_ns, channel, version, type, blob)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (thread_id, checkpoint_ns, k, str(v), b_type, b_data),
                )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint["id"],
                    parent_checkpoint_id,
                    cp_type,
                    cp_blob,
                    meta_type,
                    meta_blob,
                ),
            )
            self._conn.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        with self._lock:
            for idx, (c, v) in enumerate(writes):
                mapped_idx = WRITES_IDX_MAP.get(c, idx)
                if mapped_idx >= 0:
                    exists = self._conn.execute(
                        """
                        SELECT 1 FROM checkpoint_writes
                        WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                          AND task_id = ? AND idx = ?
                        """,
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, mapped_idx),
                    ).fetchone()
                    if exists:
                        continue
                v_type, v_blob = self.serde.dumps_typed(v)
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoint_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value, task_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        mapped_idx,
                        c,
                        v_type,
                        v_blob,
                        task_path,
                    ),
                )
            self._conn.commit()

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        query = (
            "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
            "type, checkpoint, metadata_type, metadata FROM checkpoints"
        )
        clauses: list[str] = []
        params: list[Any] = []
        if config:
            clauses.append("thread_id = ?")
            params.append(str(config["configurable"]["thread_id"]))
            if config["configurable"].get("checkpoint_ns") is not None:
                clauses.append("checkpoint_ns = ?")
                params.append(str(config["configurable"]["checkpoint_ns"]))
            if cp_id := get_checkpoint_id(config):
                clauses.append("checkpoint_id = ?")
                params.append(cp_id)
        if before and (before_id := get_checkpoint_id(before)):
            clauses.append("checkpoint_id < ?")
            params.append(before_id)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY checkpoint_id DESC"

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()

        emitted = 0
        for thread_id, checkpoint_ns, cp_id, parent_cp_id, cp_type, cp_blob, meta_type, meta_blob in rows:
            metadata = self.serde.loads_typed((meta_type, meta_blob))
            if filter and not all(metadata.get(k) == v for k, v in filter.items()):
                continue
            if limit is not None and emitted >= limit:
                break
            emitted += 1
            checkpoint_: Checkpoint = self.serde.loads_typed((cp_type, cp_blob))
            yield CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": cp_id,
                    }
                },
                checkpoint={
                    **checkpoint_,
                    "channel_values": self._load_blobs(
                        thread_id, checkpoint_ns, checkpoint_["channel_versions"]
                    ),
                },
                metadata=metadata,
                parent_config=(
                    {
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": parent_cp_id,
                        }
                    }
                    if parent_cp_id
                    else None
                ),
                pending_writes=self._ordered_writes(thread_id, checkpoint_ns, cp_id),
            )

    def delete_thread(self, thread_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
            self._conn.execute("DELETE FROM checkpoint_blobs WHERE thread_id = ?", (thread_id,))
            self._conn.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_id,))
            self._conn.commit()

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ):
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


class SqliteStore(BaseStore):
    """Thread-safe SQLite LangGraph Store for cross-run user preferences & run archive."""

    def __init__(self, db_path: str = ".data/scout.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            _ensure_parent_dir(self.db_path)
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
                CREATE TABLE IF NOT EXISTS store_items (
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (namespace, key)
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _ns_to_str(namespace: tuple[str, ...]) -> str:
        return json.dumps(list(namespace))

    @staticmethod
    def _str_to_ns(raw: str) -> tuple[str, ...]:
        return tuple(str(x) for x in json.loads(raw))

    @staticmethod
    def _parse_dt(raw: str) -> datetime:
        return datetime.fromisoformat(raw)

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        op_list = list(ops)
        results: list[Result] = [None] * len(op_list)
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock:
            for idx, op in enumerate(op_list):
                if isinstance(op, GetOp):
                    ns_str = self._ns_to_str(op.namespace)
                    row = self._conn.execute(
                        "SELECT value_json, created_at, updated_at FROM store_items WHERE namespace = ? AND key = ?",
                        (ns_str, op.key),
                    ).fetchone()
                    if row:
                        results[idx] = Item(
                            value=json.loads(row[0]),
                            key=op.key,
                            namespace=op.namespace,
                            created_at=self._parse_dt(row[1]),
                            updated_at=self._parse_dt(row[2]),
                        )
                elif isinstance(op, PutOp):
                    ns_str = self._ns_to_str(op.namespace)
                    if op.value is None:
                        self._conn.execute(
                            "DELETE FROM store_items WHERE namespace = ? AND key = ?",
                            (ns_str, op.key),
                        )
                    else:
                        existing = self._conn.execute(
                            "SELECT created_at FROM store_items WHERE namespace = ? AND key = ?",
                            (ns_str, op.key),
                        ).fetchone()
                        created_at = existing[0] if existing else now_iso
                        self._conn.execute(
                            """
                            INSERT OR REPLACE INTO store_items (namespace, key, value_json, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (ns_str, op.key, json.dumps(dict(op.value)), created_at, now_iso),
                        )
                elif isinstance(op, SearchOp):
                    rows = self._conn.execute(
                        "SELECT namespace, key, value_json, created_at, updated_at FROM store_items ORDER BY updated_at DESC"
                    ).fetchall()
                    matched: list[SearchItem] = []
                    prefix = op.namespace_prefix
                    for ns_raw, key, val_raw, created_raw, updated_raw in rows:
                        ns = self._str_to_ns(ns_raw)
                        if len(ns) < len(prefix) or ns[: len(prefix)] != prefix:
                            continue
                        val = json.loads(val_raw)
                        if op.filter and not all(val.get(k) == v for k, v in op.filter.items()):
                            continue
                        if op.query and op.query.lower() not in val_raw.lower():
                            continue
                        matched.append(
                            SearchItem(
                                namespace=ns,
                                key=key,
                                value=val,
                                created_at=self._parse_dt(created_raw),
                                updated_at=self._parse_dt(updated_raw),
                            )
                        )
                    results[idx] = matched[op.offset : op.offset + op.limit]
                elif isinstance(op, ListNamespacesOp):
                    rows = self._conn.execute("SELECT DISTINCT namespace FROM store_items").fetchall()
                    namespaces = sorted({self._str_to_ns(r[0]) for r in rows})
                    if op.max_depth is not None:
                        namespaces = sorted({ns[: op.max_depth] for ns in namespaces})
                    results[idx] = namespaces[op.offset : op.offset + op.limit]
            self._conn.commit()
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        return await asyncio.to_thread(self.batch, ops)


_SAVER_CACHE: dict[tuple[str, str], BaseCheckpointSaver[Any]] = {}
_STORE_CACHE: dict[tuple[str, str], BaseStore] = {}
_FACTORY_LOCK = threading.RLock()


def create_checkpointer(settings: Settings | None = None) -> BaseCheckpointSaver[Any]:
    """Build or return the configured LangGraph checkpointer (`sqlite`, `memory`, or `postgres`)."""
    cfg = settings or get_settings(require_keys=False)
    backend = (cfg.checkpoint_backend or "sqlite").strip().lower()

    if backend == "memory":
        return MemorySaver()

    if backend == "sqlite":
        key = ("sqlite", cfg.sqlite_db_path)
        with _FACTORY_LOCK:
            if key not in _SAVER_CACHE:
                _SAVER_CACHE[key] = SqliteCheckpointSaver(cfg.sqlite_db_path)
            return _SAVER_CACHE[key]

    if backend == "postgres":
        if not cfg.postgres_uri:
            raise ConfigurationError("CHECKPOINT_BACKEND=postgres requires POSTGRES_URI to be set.")
        try:
            from langgraph.checkpoint.postgres import PostgresSaver  # type: ignore
        except ImportError as exc:
            raise ConfigurationError(
                "CHECKPOINT_BACKEND=postgres requires `langgraph-checkpoint-postgres` to be installed."
            ) from exc
        key = ("postgres", cfg.postgres_uri)
        with _FACTORY_LOCK:
            if key not in _SAVER_CACHE:
                cm = PostgresSaver.from_conn_string(cfg.postgres_uri)
                saver = cm.__enter__()
                if hasattr(saver, "setup"):
                    saver.setup()
                _SAVER_CACHE[key] = saver
            return _SAVER_CACHE[key]

    raise ConfigurationError(
        f"Unsupported CHECKPOINT_BACKEND={backend!r}. Expected 'sqlite', 'memory', or 'postgres'."
    )


def create_store(settings: Settings | None = None) -> BaseStore:
    """Build or return the configured LangGraph BaseStore (`sqlite`, `memory`, or `postgres`)."""
    cfg = settings or get_settings(require_keys=False)
    backend = (cfg.checkpoint_backend or "sqlite").strip().lower()

    if backend == "memory":
        key = ("memory", "default")
        with _FACTORY_LOCK:
            if key not in _STORE_CACHE:
                _STORE_CACHE[key] = InMemoryStore()
            return _STORE_CACHE[key]

    if backend == "sqlite":
        key = ("sqlite", cfg.sqlite_db_path)
        with _FACTORY_LOCK:
            if key not in _STORE_CACHE:
                _STORE_CACHE[key] = SqliteStore(cfg.sqlite_db_path)
            return _STORE_CACHE[key]

    if backend == "postgres":
        if not cfg.postgres_uri:
            raise ConfigurationError("CHECKPOINT_BACKEND=postgres requires POSTGRES_URI to be set.")
        try:
            from langgraph.store.postgres import PostgresStore  # type: ignore
        except ImportError as exc:
            raise ConfigurationError(
                "CHECKPOINT_BACKEND=postgres requires `langgraph-checkpoint-postgres` with PostgresStore."
            ) from exc
        key = ("postgres", cfg.postgres_uri)
        with _FACTORY_LOCK:
            if key not in _STORE_CACHE:
                cm = PostgresStore.from_conn_string(cfg.postgres_uri)
                store = cm.__enter__()
                if hasattr(store, "setup"):
                    store.setup()
                _STORE_CACHE[key] = store
            return _STORE_CACHE[key]

    raise ConfigurationError(
        f"Unsupported CHECKPOINT_BACKEND={backend!r}. Expected 'sqlite', 'memory', or 'postgres'."
    )


def reset_persistence_caches() -> None:
    """Close and clear cached persistence instances (primarily for test isolation)."""
    with _FACTORY_LOCK:
        for obj in list(_SAVER_CACHE.values()) + list(_STORE_CACHE.values()):
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        _SAVER_CACHE.clear()
        _STORE_CACHE.clear()
