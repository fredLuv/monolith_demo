from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .joiner import TrainingExample
from .parameter_store import ParameterServer, sigmoid
from .service_stack import MonolithLocalStack


def auc(scores: list[float], labels: list[int]) -> float:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return 0.5
    ranked = sorted(zip(scores, labels), key=lambda pair: pair[0])
    rank_sum = 0.0
    for idx, (_, label) in enumerate(ranked, start=1):
        if label == 1:
            rank_sum += idx
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


@dataclass
class PendingAction:
    due_step: int
    request_id: str
    clicked_item_id: str | None
    ts_ms: int


class GroundTruthWorld:
    def __init__(self, user_ids: list[str], item_ids: list[str], context_dim: int, seed: int = 11):
        self.rng = random.Random(seed)
        self.user_truth = {user_id: np.array([self.rng.uniform(-1, 1) for _ in range(8)]) for user_id in user_ids}
        self.item_truth = {item_id: np.array([self.rng.uniform(-1, 1) for _ in range(8)]) for item_id in item_ids}
        self.context_weights = np.array([self.rng.uniform(-0.5, 0.5) for _ in range(context_dim)])
        self.shift_active = False

    def maybe_shift(self, step: int, shift_step: int) -> None:
        if self.shift_active or step < shift_step:
            return
        self.shift_active = True
        for item_id, vec in self.item_truth.items():
            if item_id.endswith(("0", "1", "2")):
                self.item_truth[item_id] = vec * 1.4
        self.context_weights = self.context_weights[::-1] * 1.2

    def click_probability(self, user_id: str, item_id: str, context: list[float]) -> float:
        raw = float(np.dot(self.user_truth[user_id], self.item_truth[item_id]) + np.dot(self.context_weights, context))
        return sigmoid(raw)


def generate_context(step: int) -> list[float]:
    hour_phase = (step % 24) / 24.0
    return [
        math.sin(2.0 * math.pi * hour_phase),
        math.cos(2.0 * math.pi * hour_phase),
        1.0 if step % 7 in (5, 6) else 0.0,
    ]


def sample_candidates(rng: random.Random, item_ids: list[str], k: int) -> list[str]:
    return rng.sample(item_ids, k=k)


def build_historical_examples(
    world: GroundTruthWorld,
    user_ids: list[str],
    item_ids: list[str],
    count: int,
    seed: int,
) -> list[TrainingExample]:
    rng = random.Random(seed)
    examples: list[TrainingExample] = []
    for idx in range(count):
        user_id = rng.choice(user_ids)
        item_id = rng.choice(item_ids)
        context = generate_context(idx)
        prob = world.click_probability(user_id, item_id, context)
        label = 1 if rng.random() < prob else 0
        examples.append(TrainingExample(user_id=user_id, item_id=item_id, context=context, label=label, ts_ms=idx * 1000))
    return examples


def evaluate_model(
    server: ParameterServer,
    world: GroundTruthWorld,
    user_ids: list[str],
    item_ids: list[str],
    count: int,
    seed: int,
    start_ms: int,
) -> float:
    rng = random.Random(seed)
    scores: list[float] = []
    labels: list[int] = []
    for idx in range(count):
        user_id = rng.choice(user_ids)
        item_id = rng.choice(item_ids)
        context = generate_context(idx)
        _, corrected = server.score(user_id, item_id, context, now_ms=start_ms + idx)
        prob = world.click_probability(user_id, item_id, context)
        label = 1 if rng.random() < prob else 0
        scores.append(corrected)
        labels.append(label)
    return auc(scores, labels)


def post_json(url: str, payload: dict[str, object]) -> dict[str, object]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def run_demo(output_dir: Path | None = None) -> dict[str, object]:
    output_dir = output_dir or Path.cwd() / "run_output"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(23)
    np.random.seed(23)

    rng = random.Random(23)
    user_ids = [f"user:{idx}" for idx in range(20)]
    item_ids = [f"item:{idx}" for idx in range(120)]
    context_dim = 3
    negative_keep_prob = 0.35
    embedding_dim = 8
    table_ttl_ms = 80_000
    admission_threshold = 2
    namespace = "monolith-demo"
    http_port = int(os.environ.get("MONOLITH_HTTP_PORT", "8766"))
    redis_host = os.environ.get("MONOLITH_REDIS_HOST", "127.0.0.1")
    redis_port = int(os.environ.get("MONOLITH_REDIS_PORT", "6380"))

    world = GroundTruthWorld(user_ids, item_ids, context_dim=context_dim)
    historical_examples = build_historical_examples(world, user_ids, item_ids, count=1800, seed=999)

    stack = MonolithLocalStack(
        output_dir=output_dir,
        redis_host=redis_host,
        redis_port=redis_port,
        http_port=http_port,
        namespace=namespace,
        embedding_dim=embedding_dim,
        context_dim=context_dim,
        negative_keep_prob=negative_keep_prob,
        table_ttl_ms=table_ttl_ms,
        admission_threshold=admission_threshold,
    )
    stack.seed_batch_examples(historical_examples)
    stack.start()

    base_url = f"http://127.0.0.1:{http_port}"
    online_start_ms = len(historical_examples) * 1000
    total_requests = 420
    failure_step = 270
    shift_step = 210
    pending_actions: deque[PendingAction] = deque()
    scores: list[float] = []
    labels: list[int] = []
    failure_recoveries = 0

    try:
        for step in range(total_requests):
            now_ms = online_start_ms + step * 1000
            world.maybe_shift(step, shift_step=shift_step)

            user_id = rng.choice(user_ids)
            candidates = sample_candidates(rng, item_ids, k=8)
            context = generate_context(step)
            response = post_json(
                f"{base_url}/recommend",
                {
                    "user_id": user_id,
                    "candidate_item_ids": candidates,
                    "context": context,
                    "ts_ms": now_ms,
                    "top_k": 5,
                },
            )

            ranked_items = list(response["ranked_items"])
            shown = [str(row["item_id"]) for row in ranked_items]
            corrected_logits = {str(row["item_id"]): float(row["corrected_logit"]) for row in ranked_items}

            click_probs = [world.click_probability(user_id, item_id, context) for item_id in shown]
            best_prob = max(click_probs)
            clicked_item_id = shown[click_probs.index(best_prob)] if rng.random() < best_prob else None
            pending_actions.append(
                PendingAction(
                    due_step=step + rng.randint(2, 60),
                    request_id=str(response["request_id"]),
                    clicked_item_id=clicked_item_id,
                    ts_ms=now_ms + 500,
                )
            )

            top_item = shown[0]
            scores.append(corrected_logits[top_item])
            labels.append(1 if clicked_item_id == top_item else 0)

            while pending_actions and pending_actions[0].due_step <= step:
                pending = pending_actions.popleft()
                post_json(
                    f"{base_url}/action",
                    {
                        "request_id": pending.request_id,
                        "clicked_item_id": pending.clicked_item_id,
                        "ts_ms": pending.ts_ms,
                    },
                )

            if step > 0 and step % 90 == 0:
                stack.snapshot_now()
            if step == failure_step:
                stack.wait_until_idle(timeout_s=2.0)
                stack.restore_training_from_snapshot()
                failure_recoveries += 1

            with stack.training_lock:
                stack.training_ps.expire(now_ms)
            with stack.serving_lock:
                stack.serving_ps.expire(now_ms)
            time.sleep(0.005)

        while pending_actions:
            pending = pending_actions.popleft()
            post_json(
                f"{base_url}/action",
                {
                    "request_id": pending.request_id,
                    "clicked_item_id": pending.clicked_item_id,
                    "ts_ms": pending.ts_ms,
                },
            )

        stack.wait_until_idle(timeout_s=5.0)
        stack.flush_sync()
        stack.snapshot_now()

        with stack.serving_lock:
            eval_auc = evaluate_model(
                stack.serving_ps,
                world,
                user_ids=user_ids,
                item_ids=item_ids,
                count=600,
                seed=1234,
                start_ms=online_start_ms + total_requests * 1000,
            )
        stack_stats = stack.stats()
    finally:
        stack.stop()

    results = {
        "requests": total_requests,
        "joined_examples": stack_stats["metrics"]["training_examples_written"],
        "dropped_actions": stack_stats["metrics"]["action_events_written"] - stack_stats["metrics"]["action_events_processed"],
        "online_auc": round(auc(scores, labels), 4),
        "eval_auc": round(eval_auc, 4),
        "training_user_rows": stack_stats["training_user_rows"],
        "training_item_rows": stack_stats["training_item_rows"],
        "serving_user_rows": stack_stats["serving_user_rows"],
        "serving_item_rows": stack_stats["serving_item_rows"],
        "sparse_syncs": stack_stats["sparse_syncs"],
        "dense_syncs": stack_stats["dense_syncs"],
        "feature_store": stack_stats["feature_store"],
        "failure_recoveries": failure_recoveries,
        "snapshot_dir": str(output_dir / "snapshots" / "latest"),
        "concept_shift_step": shift_step,
        "negative_keep_prob": negative_keep_prob,
        "service_metrics": stack_stats["metrics"],
    }

    summary_path = output_dir / "summary.txt"
    summary_lines = [f"{key}: {value}" for key, value in results.items()]
    summary_path.write_text("\n".join(summary_lines) + "\n")
    print("\n".join(summary_lines))
    return results


if __name__ == "__main__":
    run_demo(Path.cwd() / "run_output")
