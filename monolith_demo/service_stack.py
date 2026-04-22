from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import redis

from .joiner import ActionRecord, FeatureRecord, OnlineJoiner, TrainingExample
from .kv import FeatureStore
from .parameter_store import ParameterServer

MAX_REQUEST_BODY_BYTES = 32_768


@dataclass
class ServiceMetrics:
    feature_events_written: int = 0
    feature_events_processed: int = 0
    action_events_written: int = 0
    action_events_processed: int = 0
    training_examples_written: int = 0
    training_examples_processed: int = 0


class MonolithLocalStack:
    def __init__(
        self,
        output_dir: Path,
        redis_host: str,
        redis_port: int,
        http_port: int,
        namespace: str,
        embedding_dim: int,
        context_dim: int,
        negative_keep_prob: float,
        table_ttl_ms: int,
        admission_threshold: int,
    ):
        self.output_dir = output_dir
        self.redis_host = redis_host
        self.redis_port = redis_port
        self.http_port = http_port
        self.namespace = namespace
        self.redis = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
        self.feature_store = FeatureStore(output_dir / "joiner_features.sqlite", cache_capacity=32)
        self.joiner = OnlineJoiner(self.feature_store, negative_keep_prob=negative_keep_prob, seed=101)
        self.training_ps = ParameterServer(
            name="training-ps",
            embedding_dim=embedding_dim,
            context_dim=context_dim,
            negative_keep_prob=negative_keep_prob,
            table_ttl_ms=table_ttl_ms,
            admission_threshold=admission_threshold,
        )
        self.serving_ps = ParameterServer(
            name="serving-ps",
            embedding_dim=embedding_dim,
            context_dim=context_dim,
            negative_keep_prob=negative_keep_prob,
            table_ttl_ms=table_ttl_ms,
            admission_threshold=admission_threshold,
        )
        self.training_lock = threading.Lock()
        self.serving_lock = threading.Lock()
        self.metrics = ServiceMetrics()
        self.stop_event = threading.Event()
        self.http_server: ThreadingHTTPServer | None = None
        self.threads: list[threading.Thread] = []
        self.snapshot_dir = output_dir / "snapshots" / "latest"

    def _stream_key(self, name: str) -> str:
        return f"{self.namespace}:{name}"

    def _clear_namespace(self) -> None:
        cursor = 0
        keys: list[str] = []
        pattern = f"{self.namespace}:*"
        while True:
            cursor, batch = self.redis.scan(cursor=cursor, match=pattern, count=100)
            keys.extend(batch)
            if cursor == 0:
                break
        if keys:
            self.redis.delete(*keys)

    def seed_batch_examples(self, examples: list[TrainingExample]) -> None:
        with self.training_lock:
            for example in examples:
                self.training_ps.train(example)
            with self.serving_lock:
                self.training_ps.sync_sparse_to(self.serving_ps)
                self.training_ps.sync_dense_to(self.serving_ps)
            self.training_ps.snapshot(self.snapshot_dir)

    def start(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.redis.ping()
        self._clear_namespace()

        self.http_server = ThreadingHTTPServer(("127.0.0.1", self.http_port), self._make_handler())
        self.http_server.daemon_threads = True

        self.threads = [
            threading.Thread(target=self.http_server.serve_forever, daemon=True, name="api"),
            threading.Thread(target=self._feature_worker_loop, daemon=True, name="feature-worker"),
            threading.Thread(target=self._action_worker_loop, daemon=True, name="action-worker"),
            threading.Thread(target=self._training_worker_loop, daemon=True, name="training-worker"),
            threading.Thread(target=self._sync_worker_loop, daemon=True, name="sync-worker"),
            threading.Thread(target=self._snapshot_worker_loop, daemon=True, name="snapshot-worker"),
        ]
        for thread in self.threads:
            thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.http_server is not None:
            self.http_server.shutdown()
            self.http_server.server_close()
        for thread in self.threads:
            thread.join(timeout=2.0)

    def recommend(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_id = str(payload["user_id"])
        candidate_item_ids = list(payload["candidate_item_ids"])
        context = list(payload["context"])
        ts_ms = int(payload["ts_ms"])
        top_k = int(payload.get("top_k", 5))

        request_id = str(uuid.uuid4())
        with self.serving_lock:
            ranked = []
            for item_id in candidate_item_ids:
                raw_logit, corrected_logit = self.serving_ps.score(user_id, item_id, context, now_ms=ts_ms)
                ranked.append(
                    {
                        "item_id": item_id,
                        "raw_logit": raw_logit,
                        "corrected_logit": corrected_logit,
                    }
                )
        ranked.sort(key=lambda row: row["corrected_logit"], reverse=True)
        shown = ranked[:top_k]

        feature_record = FeatureRecord(
            request_id=request_id,
            user_id=user_id,
            candidate_item_ids=[row["item_id"] for row in shown],
            context=context,
            ts_ms=ts_ms,
        )
        self.redis.xadd(
            self._stream_key("features"),
            {
                "request_id": feature_record.request_id,
                "user_id": feature_record.user_id,
                "candidate_item_ids": json.dumps(feature_record.candidate_item_ids),
                "context": json.dumps(feature_record.context),
                "ts_ms": feature_record.ts_ms,
            },
        )
        self.metrics.feature_events_written += 1
        return {"request_id": request_id, "ranked_items": shown}

    def record_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = ActionRecord(
            request_id=str(payload["request_id"]),
            clicked_item_id=payload.get("clicked_item_id"),
            ts_ms=int(payload["ts_ms"]),
        )
        self.redis.xadd(
            self._stream_key("actions"),
            {
                "request_id": action.request_id,
                "clicked_item_id": action.clicked_item_id or "",
                "ts_ms": action.ts_ms,
            },
        )
        self.metrics.action_events_written += 1
        return {"ok": True}

    def wait_until_idle(self, timeout_s: float = 5.0) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if (
                self.metrics.feature_events_processed >= self.metrics.feature_events_written
                and self.metrics.action_events_processed >= self.metrics.action_events_written
                and self.metrics.training_examples_processed >= self.metrics.training_examples_written
            ):
                return True
            time.sleep(0.05)
        return False

    def flush_sync(self) -> None:
        with self.training_lock:
            with self.serving_lock:
                self.training_ps.sync_sparse_to(self.serving_ps)
                self.training_ps.sync_dense_to(self.serving_ps)

    def snapshot_now(self) -> None:
        with self.training_lock:
            self.training_ps.snapshot(self.snapshot_dir)

    def restore_training_from_snapshot(self) -> None:
        with self.training_lock:
            self.training_ps = ParameterServer.restore(
                self.snapshot_dir,
                table_ttl_ms=self.training_ps.user_table.ttl_ms,
                admission_threshold=self.training_ps.user_table.admission_threshold,
            )

    def stats(self) -> dict[str, Any]:
        with self.training_lock:
            with self.serving_lock:
                return {
                    "training_user_rows": self.training_ps.user_table.rows.size,
                    "training_item_rows": self.training_ps.item_table.rows.size,
                    "serving_user_rows": self.serving_ps.user_table.rows.size,
                    "serving_item_rows": self.serving_ps.item_table.rows.size,
                    "sparse_syncs": self.training_ps.sparse_syncs,
                    "dense_syncs": self.training_ps.dense_syncs,
                    "feature_store": self.feature_store.stats(),
                    "metrics": self.metrics.__dict__.copy(),
                }

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        stack = self

        class Handler(BaseHTTPRequestHandler):
            def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
                )
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode("utf-8"))

            def do_POST(self) -> None:  # noqa: N802
                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"error": "invalid Content-Length"})
                    return

                if content_length > MAX_REQUEST_BODY_BYTES:
                    self._send_json(413, {"error": "request body too large"})
                    return

                raw_body = self.rfile.read(content_length)
                try:
                    payload = json.loads(raw_body or b"{}")
                except json.JSONDecodeError:
                    self._send_json(400, {"error": "invalid JSON body"})
                    return

                try:
                    if self.path == "/recommend":
                        response = stack.recommend(payload)
                    elif self.path == "/action":
                        response = stack.record_action(payload)
                    else:
                        self._send_json(404, {"error": "unknown endpoint"})
                        return
                except Exception as exc:  # pragma: no cover - surfaced in demo output
                    self._send_json(500, {"error": str(exc)})
                    return

                self._send_json(200, response)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A003
                return

        return Handler

    def _feature_worker_loop(self) -> None:
        last_id = "0-0"
        while not self.stop_event.is_set():
            events = self.redis.xread({self._stream_key("features"): last_id}, count=32, block=250)
            if not events:
                continue
            for _, stream_events in events:
                for event_id, payload in stream_events:
                    record = FeatureRecord(
                        request_id=payload["request_id"],
                        user_id=payload["user_id"],
                        candidate_item_ids=json.loads(payload["candidate_item_ids"]),
                        context=json.loads(payload["context"]),
                        ts_ms=int(payload["ts_ms"]),
                    )
                    self.joiner.record_features(record)
                    self.metrics.feature_events_processed += 1
                    last_id = event_id

    def _action_worker_loop(self) -> None:
        last_id = "0-0"
        while not self.stop_event.is_set():
            events = self.redis.xread({self._stream_key("actions"): last_id}, count=32, block=250)
            if not events:
                continue
            for _, stream_events in events:
                for event_id, payload in stream_events:
                    action = ActionRecord(
                        request_id=payload["request_id"],
                        clicked_item_id=payload["clicked_item_id"] or None,
                        ts_ms=int(payload["ts_ms"]),
                    )
                    examples = self.joiner.join_action(action)
                    for example in examples:
                        self.redis.xadd(
                            self._stream_key("training_examples"),
                            {
                                "user_id": example.user_id,
                                "item_id": example.item_id,
                                "context": json.dumps(example.context),
                                "label": example.label,
                                "ts_ms": example.ts_ms,
                            },
                        )
                        self.metrics.training_examples_written += 1
                    self.metrics.action_events_processed += 1
                    last_id = event_id

    def _training_worker_loop(self) -> None:
        last_id = "0-0"
        while not self.stop_event.is_set():
            events = self.redis.xread({self._stream_key("training_examples"): last_id}, count=64, block=250)
            if not events:
                continue
            for _, stream_events in events:
                for event_id, payload in stream_events:
                    example = TrainingExample(
                        user_id=payload["user_id"],
                        item_id=payload["item_id"],
                        context=json.loads(payload["context"]),
                        label=int(payload["label"]),
                        ts_ms=int(payload["ts_ms"]),
                    )
                    with self.training_lock:
                        self.training_ps.train(example)
                    self.metrics.training_examples_processed += 1
                    last_id = event_id

    def _sync_worker_loop(self) -> None:
        sparse_interval_s = 0.20
        dense_interval_s = 0.75
        next_sparse = time.time() + sparse_interval_s
        next_dense = time.time() + dense_interval_s
        while not self.stop_event.is_set():
            now = time.time()
            if now >= next_sparse:
                with self.training_lock:
                    with self.serving_lock:
                        self.training_ps.sync_sparse_to(self.serving_ps)
                next_sparse = now + sparse_interval_s
            if now >= next_dense:
                with self.training_lock:
                    with self.serving_lock:
                        self.training_ps.sync_dense_to(self.serving_ps)
                next_dense = now + dense_interval_s
            time.sleep(0.03)

    def _snapshot_worker_loop(self) -> None:
        interval_s = 0.8
        next_snapshot = time.time() + interval_s
        while not self.stop_event.is_set():
            now = time.time()
            if now >= next_snapshot:
                self.snapshot_now()
                next_snapshot = now + interval_s
            time.sleep(0.05)
