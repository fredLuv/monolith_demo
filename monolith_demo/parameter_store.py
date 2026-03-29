from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embeddings import CollisionlessEmbeddingTable
from .joiner import TrainingExample


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class DenseParameters:
    weights: list[float]
    bias: float


class ParameterServer:
    def __init__(
        self,
        name: str,
        embedding_dim: int,
        context_dim: int,
        negative_keep_prob: float,
        table_ttl_ms: int,
        admission_threshold: int,
    ):
        self.name = name
        self.embedding_dim = embedding_dim
        self.context_dim = context_dim
        self.negative_keep_prob = negative_keep_prob
        self.user_table = CollisionlessEmbeddingTable(
            dim=embedding_dim,
            ttl_ms=table_ttl_ms,
            admission_threshold=admission_threshold,
            admission_keep_prob=0.95,
        )
        self.item_table = CollisionlessEmbeddingTable(
            dim=embedding_dim,
            ttl_ms=table_ttl_ms,
            admission_threshold=admission_threshold,
            admission_keep_prob=0.95,
        )
        self.dense = DenseParameters(weights=[0.0] * context_dim, bias=0.0)
        self.lr = 0.03
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8
        self.sparse_syncs = 0
        self.dense_syncs = 0

    def _dot(self, left: list[float], right: list[float]) -> float:
        return float(np.dot(np.array(left), np.array(right)))

    def score(self, user_id: str, item_id: str, context: list[float], now_ms: int) -> tuple[float, float]:
        user_vec = self.user_table.get_for_serving(user_id, now_ms=now_ms)
        item_vec = self.item_table.get_for_serving(item_id, now_ms=now_ms)
        raw_logit = self._dot(user_vec, item_vec) + self._dot(self.dense.weights, context) + self.dense.bias
        corrected_logit = raw_logit + float(np.log(self.negative_keep_prob))
        return raw_logit, corrected_logit

    def train(self, example: TrainingExample) -> float:
        user_vec = self.user_table.get_for_training(example.user_id, now_ms=example.ts_ms)
        item_vec = self.item_table.get_for_training(example.item_id, now_ms=example.ts_ms)
        raw_logit = self._dot(user_vec, item_vec) + self._dot(self.dense.weights, example.context) + self.dense.bias
        pred = sigmoid(raw_logit)
        error = pred - float(example.label)

        user_grad = [error * value for value in item_vec]
        item_grad = [error * value for value in user_vec]
        dense_grad = [error * value for value in example.context]

        self.user_table.apply_gradient(
            example.user_id,
            grad=user_grad,
            lr=self.lr,
            beta1=self.beta1,
            beta2=self.beta2,
            eps=self.eps,
            now_ms=example.ts_ms,
        )
        self.item_table.apply_gradient(
            example.item_id,
            grad=item_grad,
            lr=self.lr,
            beta1=self.beta1,
            beta2=self.beta2,
            eps=self.eps,
            now_ms=example.ts_ms,
        )
        for idx, value in enumerate(dense_grad):
            self.dense.weights[idx] -= self.lr * value
        self.dense.bias -= self.lr * error
        return pred

    def expire(self, now_ms: int) -> dict[str, int]:
        return {
            "user_expired": self.user_table.expire(now_ms),
            "item_expired": self.item_table.expire(now_ms),
        }

    def sync_sparse_to(self, target: ParameterServer) -> int:
        user_rows = self.user_table.export_touched_rows()
        item_rows = self.item_table.export_touched_rows()
        target.user_table.apply_sync_rows(user_rows)
        target.item_table.apply_sync_rows(item_rows)
        changed = len(user_rows) + len(item_rows)
        self.user_table.clear_touched()
        self.item_table.clear_touched()
        self.sparse_syncs += 1
        return changed

    def sync_dense_to(self, target: ParameterServer) -> None:
        target.dense = DenseParameters(weights=list(self.dense.weights), bias=self.dense.bias)
        self.dense_syncs += 1

    def snapshot(self, snapshot_dir: Path) -> None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "name": self.name,
            "embedding_dim": self.embedding_dim,
            "context_dim": self.context_dim,
            "negative_keep_prob": self.negative_keep_prob,
            "dense": {"weights": self.dense.weights, "bias": self.dense.bias},
            "user_default_weight": self.user_table.default_weight,
            "item_default_weight": self.item_table.default_weight,
        }
        (snapshot_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        (snapshot_dir / "user_rows.json").write_text(json.dumps(self.user_table.export_rows()))
        (snapshot_dir / "item_rows.json").write_text(json.dumps(self.item_table.export_rows()))

    @classmethod
    def restore(
        cls,
        snapshot_dir: Path,
        table_ttl_ms: int,
        admission_threshold: int,
    ) -> ParameterServer:
        metadata = json.loads((snapshot_dir / "metadata.json").read_text())
        instance = cls(
            name=metadata["name"],
            embedding_dim=int(metadata["embedding_dim"]),
            context_dim=int(metadata["context_dim"]),
            negative_keep_prob=float(metadata["negative_keep_prob"]),
            table_ttl_ms=table_ttl_ms,
            admission_threshold=admission_threshold,
        )
        instance.dense = DenseParameters(
            weights=list(metadata["dense"]["weights"]),
            bias=float(metadata["dense"]["bias"]),
        )
        instance.user_table.default_weight = list(metadata["user_default_weight"])
        instance.item_table.default_weight = list(metadata["item_default_weight"])
        instance.user_table.load_rows(json.loads((snapshot_dir / "user_rows.json").read_text()))
        instance.item_table.load_rows(json.loads((snapshot_dir / "item_rows.json").read_text()))
        return instance
