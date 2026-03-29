from __future__ import annotations

import json
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path


class FeatureStore:
    """In-memory cache with SQLite spillover, matching the paper's joiner idea."""

    def __init__(self, db_path: Path, cache_capacity: int = 128):
        self.db_path = db_path
        self.cache_capacity = cache_capacity
        self.cache: OrderedDict[str, dict[str, object]] = OrderedDict()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.lock = threading.Lock()
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feature_store (
              request_id TEXT PRIMARY KEY,
              payload TEXT NOT NULL
            )
            """
        )
        self.conn.commit()
        self.cache_hits = 0
        self.disk_hits = 0

    def put(self, request_id: str, payload: dict[str, object]) -> None:
        with self.lock:
            if request_id in self.cache:
                self.cache.move_to_end(request_id)
                self.cache[request_id] = payload
                return
            self.cache[request_id] = payload
            if len(self.cache) > self.cache_capacity:
                old_request_id, old_payload = self.cache.popitem(last=False)
                self.conn.execute(
                    "INSERT OR REPLACE INTO feature_store(request_id, payload) VALUES(?, ?)",
                    (old_request_id, json.dumps(old_payload)),
                )
                self.conn.commit()

    def pop(self, request_id: str) -> dict[str, object] | None:
        with self.lock:
            if request_id in self.cache:
                self.cache_hits += 1
                return self.cache.pop(request_id)

            row = self.conn.execute(
                "SELECT payload FROM feature_store WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                return None
            self.disk_hits += 1
            self.conn.execute("DELETE FROM feature_store WHERE request_id = ?", (request_id,))
            self.conn.commit()
            return json.loads(row[0])

    def stats(self) -> dict[str, int]:
        with self.lock:
            disk_rows = self.conn.execute("SELECT COUNT(*) FROM feature_store").fetchone()[0]
            return {
                "cache_size": len(self.cache),
                "disk_rows": disk_rows,
                "cache_hits": self.cache_hits,
                "disk_hits": self.disk_hits,
            }
