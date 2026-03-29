from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Generic, Iterator, TypeVar


K = TypeVar("K")
V = TypeVar("V")


@dataclass
class _Slot(Generic[K, V]):
    key: K
    value: V


class CuckooHashMap(Generic[K, V]):
    """Small collisionless hash map used to model Monolith's sparse table."""

    def __init__(self, capacity: int = 256, max_kicks: int = 64):
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = max(8, capacity)
        self.max_kicks = max_kicks
        self.table0: list[_Slot[K, V] | None] = [None] * self.capacity
        self.table1: list[_Slot[K, V] | None] = [None] * self.capacity
        self.size = 0
        self.seed0 = "seed0"
        self.seed1 = "seed1"

    def _index(self, key: K, seed: str) -> int:
        raw = f"{seed}::{key}".encode("utf-8")
        return int(hashlib.md5(raw).hexdigest(), 16) % self.capacity

    def _slots_for(self, key: K) -> tuple[int, int]:
        return self._index(key, self.seed0), self._index(key, self.seed1)

    def __contains__(self, key: K) -> bool:
        return self.get(key) is not None

    def get(self, key: K) -> V | None:
        idx0, idx1 = self._slots_for(key)
        slot0 = self.table0[idx0]
        if slot0 is not None and slot0.key == key:
            return slot0.value
        slot1 = self.table1[idx1]
        if slot1 is not None and slot1.key == key:
            return slot1.value
        return None

    def set(self, key: K, value: V) -> None:
        if self.size * 2 >= self.capacity:
            self._resize(self.capacity * 2)

        idx0, idx1 = self._slots_for(key)
        slot0 = self.table0[idx0]
        if slot0 is not None and slot0.key == key:
            slot0.value = value
            return
        slot1 = self.table1[idx1]
        if slot1 is not None and slot1.key == key:
            slot1.value = value
            return

        slot = _Slot(key, value)
        table_id = 0
        for _ in range(self.max_kicks):
            if table_id == 0:
                idx = self._index(slot.key, self.seed0)
                if self.table0[idx] is None:
                    self.table0[idx] = slot
                    self.size += 1
                    return
                slot, self.table0[idx] = self.table0[idx], slot
                table_id = 1
            else:
                idx = self._index(slot.key, self.seed1)
                if self.table1[idx] is None:
                    self.table1[idx] = slot
                    self.size += 1
                    return
                slot, self.table1[idx] = self.table1[idx], slot
                table_id = 0

        self._rehash()
        self.set(slot.key, slot.value)

    def delete(self, key: K) -> bool:
        idx0, idx1 = self._slots_for(key)
        slot0 = self.table0[idx0]
        if slot0 is not None and slot0.key == key:
            self.table0[idx0] = None
            self.size -= 1
            return True
        slot1 = self.table1[idx1]
        if slot1 is not None and slot1.key == key:
            self.table1[idx1] = None
            self.size -= 1
            return True
        return False

    def items(self) -> Iterator[tuple[K, V]]:
        for slot in self.table0:
            if slot is not None:
                yield slot.key, slot.value
        for slot in self.table1:
            if slot is not None:
                yield slot.key, slot.value

    def clear(self) -> None:
        self.table0 = [None] * self.capacity
        self.table1 = [None] * self.capacity
        self.size = 0

    def _rehash(self) -> None:
        entries = list(self.items())
        self.seed0 += "_r"
        self.seed1 += "_r"
        self.clear()
        for key, value in entries:
            self.set(key, value)

    def _resize(self, new_capacity: int) -> None:
        entries = list(self.items())
        self.capacity = new_capacity
        self.table0 = [None] * self.capacity
        self.table1 = [None] * self.capacity
        self.size = 0
        for key, value in entries:
            self.set(key, value)
