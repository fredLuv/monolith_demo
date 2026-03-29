#!/usr/bin/env bash
set -euo pipefail

/opt/homebrew/opt/redis/bin/redis-server --port 6380 --save "" --appendonly no --daemonize yes
echo "redis started on 6380"
