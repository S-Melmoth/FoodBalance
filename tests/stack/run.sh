#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
export FOODBALANCE_PORT=0
stack() {
    docker compose --env-file /dev/null -p "fbcheck$$" -f compose.yaml -f tests/stack/compose.yaml "$@"
}
trap 'stack down -v' EXIT
stack up --build -d --wait --wait-timeout 90
stack exec -T backend python - < tests/stack/check.py || {
    stack logs --tail=30 bot backend fixture ai-worker
    exit 1
}
# Replay the same updates after a restart. Both diaries and the delivery IDs must survive.
stack stop bot
stack restart backend
stack up -d --wait --wait-timeout 60 bot
stack exec -T backend python - <<'PY'
import json
import time
from urllib.request import urlopen
from app import get_history
time.sleep(3)
assert len(get_history("local")) == len(get_history("tg:42")) == 1
with urlopen("http://fixture:8090/sent", timeout=5) as response:
    assert len(json.load(response)) == 2
print("Restart and deduplication OK")
PY
