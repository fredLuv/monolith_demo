# Monolith Demo

This repo is a compact, runnable interpretation of the paper
"Monolith: Real Time Recommendation System With Collisionless Embedding Table."

It is not a production system. The goal is to make the paper's main
mechanics concrete in one place, now with a small local service stack:

- collisionless sparse tables backed by a cuckoo hash map
- frequency-based admission plus expirable embeddings
- a joiner with in-memory cache and on-disk spill
- negative sampling with log-odds correction at serving time
- split training and serving parameter stores
- touched-key sparse synchronization plus less-frequent dense sync
- snapshot and recovery after a simulated parameter-server failure
- Redis streams as a Kafka-style local event bus
- a local HTTP API for ranking requests and user action ingestion

## Paper-to-code mapping

- Collisionless embedding table:
  [monolith_demo/cuckoo.py](/Users/fred/NeoQuant/monolith_demo/monolith_demo/cuckoo.py)
  and [monolith_demo/embeddings.py](/Users/fred/NeoQuant/monolith_demo/monolith_demo/embeddings.py)
- Online joiner:
  [monolith_demo/kv.py](/Users/fred/NeoQuant/monolith_demo/monolith_demo/kv.py)
  and [monolith_demo/joiner.py](/Users/fred/NeoQuant/monolith_demo/monolith_demo/joiner.py)
- Training and serving PS split:
  [monolith_demo/parameter_store.py](/Users/fred/NeoQuant/monolith_demo/monolith_demo/parameter_store.py)
- Local service stack:
  [monolith_demo/service_stack.py](/Users/fred/NeoQuant/monolith_demo/monolith_demo/service_stack.py)
- End-to-end driver:
  [monolith_demo/simulation.py](/Users/fred/NeoQuant/monolith_demo/monolith_demo/simulation.py)

## Assumptions

The paper does not publish every production detail, so this demo uses a few
small stand-ins:

- A sliding-window count-min sketch stands in for the paper's frequency filter.
- A simple admission probability stands in for the paper's probabilistic filter.
- The model is a tiny dot-product recommender with dense context weights, not a
  full DeepFM tower stack.
- Kafka/Flink are approximated with Redis streams plus worker threads in one local process.

Even with those simplifications, the full feedback loop is preserved:

1. A client calls the local HTTP API for ranking.
2. The API writes request features into a Redis stream.
3. The feature worker stores them in cache or SQLite spill storage.
4. Delayed user actions are posted back into a Redis stream.
5. The action worker joins actions to stored features and emits training examples.
6. The training worker updates the training PS online.
7. The sync worker pushes touched sparse rows to the serving PS and syncs dense weights less often.
8. The snapshot worker checkpoints the training PS.
9. The driver simulates a PS failure and restores from the latest snapshot.

## Standalone Repo

This folder is meant to work as its own repo.

- [requirements.txt](/Users/fred/NeoQuant/monolith_demo/requirements.txt)
- [requirements.lock](/Users/fred/NeoQuant/monolith_demo/requirements.lock)
- [scripts/create_venv.sh](/Users/fred/NeoQuant/monolith_demo/scripts/create_venv.sh)
- [scripts/start_redis.sh](/Users/fred/NeoQuant/monolith_demo/scripts/start_redis.sh)
- [scripts/run_demo.sh](/Users/fred/NeoQuant/monolith_demo/scripts/run_demo.sh)
- [scripts/stop_redis.sh](/Users/fred/NeoQuant/monolith_demo/scripts/stop_redis.sh)

## Run

Create the local environment:

```bash
cd /Users/fred/NeoQuant/monolith_demo
./scripts/create_venv.sh
```

Start Redis:

```bash
cd /Users/fred/NeoQuant/monolith_demo
./scripts/start_redis.sh
```

Run the demo:

```bash
cd /Users/fred/NeoQuant/monolith_demo
./scripts/run_demo.sh
```

Stop Redis when done:

```bash
cd /Users/fred/NeoQuant/monolith_demo
./scripts/stop_redis.sh
```

The run writes:

- `run_output/joiner_features.sqlite`
- `run_output/snapshots/latest`
- `run_output/summary.txt`

## Verify

```bash
cd /Users/fred/NeoQuant/monolith_demo
PYTHONPATH=/Users/fred/NeoQuant/monolith_demo .venv/bin/python -c "from monolith_demo import run_demo; r=run_demo(__import__('pathlib').Path('/tmp/monolith_demo_check')); assert r['failure_recoveries']==1; assert r['joined_examples']>0; assert r['eval_auc']>=0.55; print('SMOKE_OK')"
```
