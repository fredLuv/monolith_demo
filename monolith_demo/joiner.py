from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from .kv import FeatureStore


@dataclass
class FeatureRecord:
    request_id: str
    user_id: str
    candidate_item_ids: list[str]
    context: list[float]
    ts_ms: int


@dataclass
class ActionRecord:
    request_id: str
    clicked_item_id: str | None
    ts_ms: int


@dataclass
class TrainingExample:
    user_id: str
    item_id: str
    context: list[float]
    label: int
    ts_ms: int


class OnlineJoiner:
    def __init__(self, feature_store: FeatureStore, negative_keep_prob: float, seed: int = 7):
        self.feature_store = feature_store
        self.negative_keep_prob = negative_keep_prob
        self.rng = random.Random(seed)

    def record_features(self, record: FeatureRecord) -> None:
        self.feature_store.put(record.request_id, asdict(record))

    def join_action(self, action: ActionRecord) -> list[TrainingExample]:
        payload = self.feature_store.pop(action.request_id)
        if payload is None:
            return []

        record = FeatureRecord(**payload)
        examples: list[TrainingExample] = []

        if action.clicked_item_id is not None:
            examples.append(
                TrainingExample(
                    user_id=record.user_id,
                    item_id=action.clicked_item_id,
                    context=record.context,
                    label=1,
                    ts_ms=action.ts_ms,
                )
            )

        for item_id in record.candidate_item_ids:
            if item_id == action.clicked_item_id:
                continue
            if self.rng.random() <= self.negative_keep_prob:
                examples.append(
                    TrainingExample(
                        user_id=record.user_id,
                        item_id=item_id,
                        context=record.context,
                        label=0,
                        ts_ms=action.ts_ms,
                    )
                )
        return examples
