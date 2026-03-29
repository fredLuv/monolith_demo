from __future__ import annotations

import hashlib
import math
import time


class CountMinSketch:
    def __init__(self, width: int, depth: int):
        if width <= 0 or depth <= 0:
            raise ValueError("width and depth must be > 0")
        self.width = width
        self.depth = depth
        self.table = [[0] * width for _ in range(depth)]

    def _index(self, key: str, row: int) -> int:
        raw = f"seed-{row}::{key}".encode("utf-8")
        return int(hashlib.md5(raw).hexdigest(), 16) % self.width

    def add(self, key: str, count: int = 1) -> None:
        for row in range(self.depth):
            self.table[row][self._index(key, row)] += count

    def estimate(self, key: str) -> int:
        return min(self.table[row][self._index(key, row)] for row in range(self.depth))

    def clear(self) -> None:
        for row in range(self.depth):
            for col in range(self.width):
                self.table[row][col] = 0


class SlidingWindowFrequencyEstimator:
    def __init__(
        self,
        width: int,
        depth: int,
        window_ms: int,
        num_buckets: int,
        start_ms: int | None = None,
    ):
        if window_ms <= 0 or num_buckets <= 0:
            raise ValueError("window_ms and num_buckets must be > 0")
        self.window_ms = window_ms
        self.num_buckets = num_buckets
        self.bucket_width_ms = max(1, math.ceil(window_ms / num_buckets))
        self.buckets = [CountMinSketch(width, depth) for _ in range(num_buckets)]
        self.current_bucket = 0
        self.bucket_start_ms = start_ms if start_ms is not None else int(time.time() * 1000)

    def _advance(self, now_ms: int) -> None:
        if now_ms < self.bucket_start_ms:
            raise ValueError("now_ms must be monotonic")
        shifts = (now_ms - self.bucket_start_ms) // self.bucket_width_ms
        if shifts <= 0:
            return
        shifts = min(shifts, self.num_buckets)
        for step in range(1, shifts + 1):
            idx = (self.current_bucket + step) % self.num_buckets
            self.buckets[idx].clear()
        self.current_bucket = (self.current_bucket + shifts) % self.num_buckets
        self.bucket_start_ms += shifts * self.bucket_width_ms

    def add(self, key: str, now_ms: int, count: int = 1) -> None:
        self._advance(now_ms)
        self.buckets[self.current_bucket].add(key, count=count)

    def estimate(self, key: str, now_ms: int) -> int:
        self._advance(now_ms)
        return sum(bucket.estimate(key) for bucket in self.buckets)
