#!/usr/bin/env bash
set -euo pipefail

/opt/homebrew/opt/redis/bin/redis-cli -p 6380 shutdown
echo "redis stopped on 6380"
