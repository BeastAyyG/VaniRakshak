"""Durable SQLite store behind :class:`vanirakshak.verdict_v2.LatchRegistry`.

Why it exists: a BLOCK latch held only in memory is forgotten by a server
restart, which would let a caller escape the interlock by waiting for a
deploy. This file keeps one row per ``session_id`` and fails closed:

* writes are committed (``synchronous=FULL``, WAL) before the caller proceeds,
  so a crash cannot leave a latch the server believed it had written;
* a store that cannot be opened or read is moved aside (``<path>.corrupt-<ts>``),
  a fresh store is created with a persistent ``degraded`` flag, and every
  session id the registry cannot find is then treated as latched;
* nothing is deleted except bounded eviction, which is logged at ERROR.

The store is a runtime artifact. Keep it out of Git (``.gitignore`` covers it).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEGRADED_UNREADABLE = "latch_store_unreadable"
DEGRADED_WRITE_FAILED = "latch_store_write_failed"

Record = Dict[str, Any]  # {"state","reason","since_seq","release"}


class LatchStoreError(RuntimeError):
    """A durable write failed. The caller must not treat the change as made."""


class SqliteLatchStore:
    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.degraded_reason: Optional[str] = None
        self.quarantined_to: Optional[Path] = None
        self._conn: Optional[sqlite3.Connection] = None
        try:
            self._conn = self._connect()
        except (sqlite3.Error, OSError, ValueError) as e:
            logger.error("latch store %s unreadable (%s); failing closed", self.path, e)
            self._close()
            self._quarantine()
            self.degraded_reason = DEGRADED_UNREADABLE
            try:
                self._conn = self._connect()
                self._set_meta("degraded", DEGRADED_UNREADABLE)
            except (sqlite3.Error, OSError, ValueError) as e2:
                logger.error("latch store %s cannot be recreated (%s); latches are memory-only "
                             "and every unknown session is treated as latched", self.path, e2)
                self._close()

    # -- connection ------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=5.0, check_same_thread=False, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            row = conn.execute("PRAGMA quick_check").fetchone()
            if not row or row[0] != "ok":
                raise sqlite3.DatabaseError(f"quick_check failed: {row}")
            conn.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS latches ("
                " session_id TEXT PRIMARY KEY, state TEXT NOT NULL CHECK (state IN ('latched','released')),"
                " reason TEXT, since_seq INTEGER, release_json TEXT, updated_ms INTEGER NOT NULL)"
            )
            ver = conn.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone()
            if ver is None:
                conn.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
            elif ver[0] != str(SCHEMA_VERSION):
                raise sqlite3.DatabaseError(f"unsupported latch store schema {ver[0]!r}")
            flag = conn.execute("SELECT v FROM meta WHERE k='degraded'").fetchone()
            if flag is not None:
                self.degraded_reason = flag[0] or DEGRADED_UNREADABLE
        except BaseException:
            conn.close()
            raise
        return conn

    def _close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None

    def close(self) -> None:
        self._close()

    def _quarantine(self) -> None:
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        for suffix in ("", "-wal", "-shm"):
            src = Path(str(self.path) + suffix)
            if not src.exists():
                continue
            dst = Path(f"{self.path}.corrupt-{stamp}{suffix}")
            try:
                src.replace(dst)
                if suffix == "":
                    self.quarantined_to = dst
                    logger.error("latch store moved aside to %s; review it before deleting", dst)
            except OSError as e:
                logger.error("could not move latch store %s aside: %s", src, e)

    # -- reads -----------------------------------------------------------
    def load(self) -> List[Tuple[str, Record]]:
        """All rows, oldest first. A row that cannot be parsed degrades the store."""
        if self._conn is None:
            return []
        out: List[Tuple[str, Record]] = []
        try:
            rows = self._conn.execute(
                "SELECT session_id, state, reason, since_seq, release_json FROM latches "
                "ORDER BY updated_ms, rowid").fetchall()
            for sid, state, reason, since_seq, rel in rows:
                out.append((sid, {"state": state, "reason": reason, "since_seq": since_seq,
                                  "release": json.loads(rel) if rel else None}))
        except (sqlite3.Error, ValueError) as e:
            logger.error("latch store %s unreadable on load (%s); failing closed", self.path, e)
            self.degraded_reason = DEGRADED_UNREADABLE
            return out
        return out

    # -- writes (each is one committed transaction) ----------------------
    def _write(self, sql: str, args: tuple) -> None:
        if self._conn is None:
            raise LatchStoreError("latch store is not available")
        try:
            self._conn.execute(sql, args)
        except sqlite3.Error as e:
            raise LatchStoreError(str(e)) from e

    def _set_meta(self, k: str, v: str) -> None:
        self._write("INSERT INTO meta VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, v))

    def put_latch(self, session_id: str, reason: Optional[str], since_seq: Optional[int]) -> None:
        self._write(
            "INSERT INTO latches (session_id, state, reason, since_seq, release_json, updated_ms) "
            "VALUES (?, 'latched', ?, ?, NULL, ?) ON CONFLICT(session_id) DO UPDATE SET "
            "state='latched', reason=excluded.reason, since_seq=excluded.since_seq, "
            "release_json=NULL, updated_ms=excluded.updated_ms",
            (session_id, reason, since_seq, int(time.time() * 1000)))

    def put_release(self, session_id: str, release: Dict[str, Any]) -> None:
        self._write(
            "INSERT INTO latches (session_id, state, reason, since_seq, release_json, updated_ms) "
            "VALUES (?, 'released', NULL, NULL, ?, ?) ON CONFLICT(session_id) DO UPDATE SET "
            "state='released', reason=NULL, since_seq=NULL, release_json=excluded.release_json, "
            "updated_ms=excluded.updated_ms",
            (session_id, json.dumps(release, sort_keys=True), int(time.time() * 1000)))

    def delete(self, session_id: str) -> None:
        self._write("DELETE FROM latches WHERE session_id=?", (session_id,))
