from __future__ import annotations

import random
from dataclasses import dataclass, field

from .cuckoo import CuckooHashMap
from .frequency import SlidingWindowFrequencyEstimator


@dataclass
class AdamEmbeddingEntry:
    dim: int
    weight: list[float] = field(init=False)
    m: list[float] = field(init=False)
    v: list[float] = field(init=False)
    step: int = 0
    last_access_ms: int = 0

    def __post_init__(self) -> None:
        self.weight = [random.uniform(-0.02, 0.02) for _ in range(self.dim)]
        self.m = [0.0 for _ in range(self.dim)]
        self.v = [0.0 for _ in range(self.dim)]


class CollisionlessEmbeddingTable:
    def __init__(
        self,
        dim: int,
        init_capacity: int = 256,
        admission_threshold: int = 2,
        admission_keep_prob: float = 1.0,
        ttl_ms: int = 300_000,
        freq_window_ms: int = 120_000,
        freq_buckets: int = 6,
        sketch_width: int = 2048,
        sketch_depth: int = 4,
    ):
        self.dim = dim
        self.rows = CuckooHashMap[str, AdamEmbeddingEntry](capacity=init_capacity)
        self.default_weight = [0.0] * dim
        self.admission_threshold = admission_threshold
        self.admission_keep_prob = admission_keep_prob
        self.ttl_ms = ttl_ms
        self.freq = SlidingWindowFrequencyEstimator(
            width=sketch_width,
            depth=sketch_depth,
            window_ms=freq_window_ms,
            num_buckets=freq_buckets,
            start_ms=0,
        )
        self.touched_keys: set[str] = set()

    def observe(self, key: str, now_ms: int) -> None:
        self.freq.add(key, now_ms=now_ms)

    def estimate(self, key: str, now_ms: int) -> int:
        return self.freq.estimate(key, now_ms=now_ms)

    def has_row(self, key: str) -> bool:
        return self.rows.get(key) is not None

    def get_for_serving(self, key: str, now_ms: int) -> list[float]:
        entry = self.rows.get(key)
        if entry is None:
            return self.default_weight.copy()
        entry.last_access_ms = now_ms
        return entry.weight.copy()

    def get_for_training(self, key: str, now_ms: int) -> list[float]:
        self.observe(key, now_ms)
        entry = self.rows.get(key)
        if entry is not None:
            entry.last_access_ms = now_ms
            return entry.weight.copy()
        if self.estimate(key, now_ms) < self.admission_threshold:
            return self.default_weight.copy()
        if random.random() > self.admission_keep_prob:
            return self.default_weight.copy()
        entry = AdamEmbeddingEntry(dim=self.dim)
        entry.last_access_ms = now_ms
        self.rows.set(key, entry)
        self.touched_keys.add(key)
        return entry.weight.copy()

    def apply_gradient(
        self,
        key: str,
        grad: list[float],
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        now_ms: int,
    ) -> None:
        if len(grad) != self.dim:
            raise ValueError("gradient dimension mismatch")
        self.observe(key, now_ms)
        entry = self.rows.get(key)
        if entry is None and self.estimate(key, now_ms) >= self.admission_threshold:
            if random.random() <= self.admission_keep_prob:
                entry = AdamEmbeddingEntry(dim=self.dim)
                entry.last_access_ms = now_ms
                self.rows.set(key, entry)
                self.touched_keys.add(key)

        if entry is None:
            for idx, value in enumerate(grad):
                self.default_weight[idx] -= lr * value
            return

        entry.step += 1
        for idx, g in enumerate(grad):
            entry.m[idx] = beta1 * entry.m[idx] + (1.0 - beta1) * g
            entry.v[idx] = beta2 * entry.v[idx] + (1.0 - beta2) * (g * g)
            m_hat = entry.m[idx] / (1.0 - beta1 ** entry.step)
            v_hat = entry.v[idx] / (1.0 - beta2 ** entry.step)
            entry.weight[idx] -= lr * m_hat / ((v_hat ** 0.5) + eps)
        entry.last_access_ms = now_ms
        self.touched_keys.add(key)

    def expire(self, now_ms: int) -> int:
        expired: list[str] = []
        for key, entry in self.rows.items():
            if now_ms - entry.last_access_ms > self.ttl_ms:
                expired.append(key)
        for key in expired:
            self.rows.delete(key)
            self.touched_keys.add(key)
        return len(expired)

    def export_rows(self) -> dict[str, dict[str, object]]:
        payload: dict[str, dict[str, object]] = {}
        for key, entry in self.rows.items():
            payload[key] = {
                "weight": entry.weight,
                "m": entry.m,
                "v": entry.v,
                "step": entry.step,
                "last_access_ms": entry.last_access_ms,
            }
        return payload

    def export_touched_rows(self) -> dict[str, dict[str, object] | None]:
        payload: dict[str, dict[str, object] | None] = {}
        for key in sorted(self.touched_keys):
            entry = self.rows.get(key)
            if entry is None:
                payload[key] = None
            else:
                payload[key] = {
                    "weight": entry.weight,
                    "m": entry.m,
                    "v": entry.v,
                    "step": entry.step,
                    "last_access_ms": entry.last_access_ms,
                }
        return payload

    def clear_touched(self) -> None:
        self.touched_keys.clear()

    def load_rows(self, rows: dict[str, dict[str, object]]) -> None:
        self.rows.clear()
        for key, value in rows.items():
            entry = AdamEmbeddingEntry(dim=self.dim)
            entry.weight = list(value["weight"])
            entry.m = list(value["m"])
            entry.v = list(value["v"])
            entry.step = int(value["step"])
            entry.last_access_ms = int(value["last_access_ms"])
            self.rows.set(key, entry)

    def apply_sync_rows(self, rows: dict[str, dict[str, object] | None]) -> None:
        for key, value in rows.items():
            if value is None:
                self.rows.delete(key)
                continue
            entry = self.rows.get(key)
            if entry is None:
                entry = AdamEmbeddingEntry(dim=self.dim)
                self.rows.set(key, entry)
            entry.weight = list(value["weight"])
            entry.m = list(value["m"])
            entry.v = list(value["v"])
            entry.step = int(value["step"])
            entry.last_access_ms = int(value["last_access_ms"])
