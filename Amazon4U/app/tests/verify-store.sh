#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
app="$PWD"
catalog="$app/data/fretline-p1-v5.sqlite"
if [[ ! -f "$catalog" ]]; then
    printf '%s\n' 'Prepare data/fretline-p1-v5.sqlite before running make test.' >&2
    exit 1
fi
run=$(mktemp -d "$app/data/p2-verification.XXXXXX")
export PYTHONDONTWRITEBYTECODE=1
backend/.venv/bin/python -m pytest -q tests | tee "$run/python-tests.log"
FRETLINE_CATALOG="$catalog" FRETLINE_STATE="$run/session.sqlite" \
    backend/.venv/bin/python -m uvicorn backend.store_api:demo --factory --host 127.0.0.1 --port 0 \
    >"$run/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
url=''
for _ in {1..80}; do
    url=$(grep -oE 'http://127\.0\.0\.1:[0-9]+' "$run/server.log" | head -n1 || true)
    if [[ -n "$url" ]]; then break; fi
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep .15
done
if [[ -z "$url" ]]; then
    printf 'Demo did not start. See %s/server.log\n' "$run" >&2
    exit 1
fi
FRETLINE_TEST_URL="$url" npm --prefix frontend run test:browser -- --output="$run/browser" | tee "$run/browser-tests.log"
printf 'Verification logs and screenshots: %s\n' "$run"
